//! `iced_wgpu` shader-primitive bridge (`OuroPipeline`, `GlassPrimitive`, `SurfaceRegistry`;
//! `CORE-001` §"How the bridge works", §"Per-surface state", Slice 4 fault isolation & pre-warm,
//! Slice 5 lifecycle eviction & GPU timestamp ring).

use core::fmt;
use std::sync::Mutex;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use iced_core::Rectangle;
use iced_wgpu::graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};
use tracing::{debug, error, trace, warn};

use crate::config::{GpuTimingMode, RenderConfig};
use crate::error::{GpuError, GpuErrorKind, RenderError, RenderErrorKind};
use crate::gpu;
use crate::lifecycle::LifecyclePolicy;
use crate::looks::{FrameInput, Gpu, GpuLookState, LookId};
use crate::normalise::NormalisePass;
use crate::pipeline_state::SurfaceGpuState;
pub use crate::registry::{INITIAL_SURFACE_CAPACITY, SurfaceRegistry};
use crate::surface::{GlassSurface, PrewarmRequest, PrewarmStatus, SurfaceHandle, SurfaceKey};
use crate::timing::GpuTimingRing;
use crate::validation::{
    NormalisedBackdrop, create_and_validate_look, create_backdrop_texture, synthetic_clear_color,
};

/// Returns `true` when physical target dimensions, logical bounds, and scale factor are all
/// strictly positive and finite (`CORE-001` §"Failure": 0x0 size skips all GPU work).
///
/// ```
/// use iced_core::{Point, Rectangle, Size};
/// use ouro_render::pipeline::is_drawable_size;
///
/// let bounds = Rectangle::new(Point::ORIGIN, Size::new(400.0, 300.0));
/// assert!(is_drawable_size((800, 600), bounds, 2.0));
/// assert!(!is_drawable_size((0, 600), bounds, 2.0));
/// assert!(!is_drawable_size((800, 600), bounds, 0.0));
/// ```
#[must_use]
pub fn is_drawable_size(physical: (u32, u32), bounds: Rectangle, scale: f32) -> bool {
    physical.0 > 0
        && physical.1 > 0
        && bounds.width.is_finite()
        && bounds.height.is_finite()
        && bounds.width > 0.0
        && bounds.height > 0.0
        && scale.is_finite()
        && scale > 0.0
}

/// Shared `iced_wgpu` shader [`Pipeline`] owning the normalise pass, per-surface GPU state,
/// resource eviction policy, and 16-entry GPU timestamp readback ring
/// (`CORE-001` §"How the bridge works", §"Per-surface state", §"Measurement protocol").
pub struct OuroPipeline {
    gpu: Gpu,
    format: wgpu::TextureFormat,
    normalise: NormalisePass,
    surfaces: SurfaceRegistry<SurfaceGpuState>,
    lifecycle_policy: LifecyclePolicy,
    timing: GpuTimingRing,
    oom_max_retries: u8,
    oom_cooldown: Duration,
    prewarm_max_retries: u8,
    look_creates: u64,
    look_evictions: u64,
    look_switches: u64,
    fallbacks: u64,
}

impl fmt::Debug for OuroPipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OuroPipeline")
            .field("format", &self.format)
            .field("surfaces", &self.surfaces)
            .field("lifecycle_policy", &self.lifecycle_policy)
            .field("timing", &self.timing)
            .field("look_creates", &self.look_creates)
            .field("look_evictions", &self.look_evictions)
            .finish()
    }
}

impl OuroPipeline {
    /// Construct an [`OuroPipeline`] from an explicit [`Gpu`] bundle using default config.
    #[must_use]
    pub fn with_gpu(gpu: Gpu, format: wgpu::TextureFormat) -> Self {
        Self::with_config(gpu, format, &RenderConfig::default())
    }

    /// Construct an [`OuroPipeline`] from an explicit [`Gpu`] bundle and [`RenderConfig`].
    #[must_use]
    pub fn with_config(gpu: Gpu, format: wgpu::TextureFormat, config: &RenderConfig) -> Self {
        let mut pipe = Self::with_retry_budget(
            gpu,
            format,
            *config.retry().look_oom(),
            Duration::from_secs(u64::from(*config.release_unused_after_s())),
            *config.retry().prewarm(),
        );
        pipe.apply_config(config);
        pipe
    }

    /// Construct an [`OuroPipeline`] with explicit OOM and pre-warm retry budgets.
    #[must_use]
    pub fn with_retry_budget(
        gpu: Gpu,
        format: wgpu::TextureFormat,
        oom_max_retries: u8,
        oom_cooldown: Duration,
        prewarm_max_retries: u8,
    ) -> Self {
        let normalise = NormalisePass::new(&gpu.device);
        let timing = GpuTimingRing::new(&gpu.device, &gpu.queue, GpuTimingMode::Off);
        Self {
            gpu,
            format,
            normalise,
            surfaces: SurfaceRegistry::new(),
            lifecycle_policy: LifecyclePolicy::new(oom_cooldown, true),
            timing,
            oom_max_retries,
            oom_cooldown,
            prewarm_max_retries,
            look_creates: 0,
            look_evictions: 0,
            look_switches: 0,
            fallbacks: 0,
        }
    }

    /// Hot-apply lifecycle and GPU timing settings from `config`.
    pub fn apply_config(&mut self, config: &RenderConfig) {
        self.lifecycle_policy = LifecyclePolicy::from_config(config);
        self.oom_cooldown = self.lifecycle_policy.release_unused_after();
        self.oom_max_retries = *config.retry().look_oom();
        self.prewarm_max_retries = *config.retry().prewarm();
        self.timing.set_mode(*config.gpu_timing());
    }

    /// Hot-update the resource eviction [`LifecyclePolicy`].
    pub fn set_lifecycle_policy(&mut self, policy: LifecyclePolicy) {
        self.lifecycle_policy = policy;
        self.oom_cooldown = policy.release_unused_after();
    }

    /// Current resource eviction [`LifecyclePolicy`].
    #[must_use]
    pub const fn lifecycle_policy(&self) -> LifecyclePolicy {
        self.lifecycle_policy
    }

    /// Hot-update the GPU timestamp query mode (`render.gpu_timing`).
    pub fn set_gpu_timing_mode(&self, mode: GpuTimingMode) {
        self.timing.set_mode(mode);
    }

    /// Current [`GpuTimingMode`].
    #[must_use]
    pub fn gpu_timing_mode(&self) -> GpuTimingMode {
        self.timing.mode()
    }

    /// `true` when the underlying Vulkan device supports encoder-level GPU timestamps.
    #[must_use]
    pub fn gpu_timing_supported(&self) -> bool {
        self.timing.gpu_supported()
    }

    /// Total number of completed GPU timestamp samples read back by the ring.
    #[must_use]
    pub fn gpu_timing_samples(&self) -> u64 {
        self.timing.samples_completed()
    }

    /// Blocking poll of in-flight GPU timestamp readbacks (intended for tests/benchmarks after
    /// `Queue::submit`). Updates each surface's [`crate::SurfaceStats::last_gpu_ns`].
    pub fn flush_gpu_timing(&self) -> usize {
        self.timing
            .poll_completed(&self.gpu.device, true, |sample| {
                if let Some(surface) = self.surfaces.surface_handle(sample.surface_key) {
                    surface.stats().record_gpu_ns(sample.gpu_ns);
                }
            })
    }

    /// Number of surfaces currently tracked by this pipeline.
    #[must_use]
    pub fn surface_count(&self) -> usize {
        self.surfaces.len()
    }

    /// `true` when `key` currently holds allocated GPU look state or backdrop textures.
    #[must_use]
    pub fn has_surface_gpu_state(&self, key: SurfaceKey) -> bool {
        self.surfaces
            .get(key)
            .is_some_and(SurfaceGpuState::has_gpu_state)
    }

    /// Total duplicate-primitive rejections (`render.duplicate_primitive`).
    #[must_use]
    pub const fn duplicate_primitives(&self) -> u64 {
        self.surfaces.duplicate_primitives()
    }

    /// Total GPU look creations (`render.look_create`; `CORE-001` acceptance 9).
    #[must_use]
    pub const fn look_creates(&self) -> u64 {
        self.look_creates
    }

    /// Total inactive/hidden GPU look evictions performed during `trim`.
    #[must_use]
    pub const fn look_evictions(&self) -> u64 {
        self.look_evictions
    }

    /// Total look switches observed across surfaces (`render.look_switches`).
    #[must_use]
    pub const fn look_switches(&self) -> u64 {
        self.look_switches
    }

    /// Total GPU-to-solid fallbacks observed (`render.fallbacks`).
    #[must_use]
    pub const fn fallbacks(&self) -> u64 {
        self.fallbacks
    }

    /// Total blur-pyramid reallocations recorded for `key` (`render.liquid.pyramid_realloc`).
    #[must_use]
    pub fn surface_pyramid_reallocs(&self, key: SurfaceKey) -> u64 {
        let Some(state) = self.surfaces.get(key) else {
            return 0;
        };
        let Some(mutex) = state.look_state.as_ref() else {
            return 0;
        };
        match mutex.lock() {
            Ok(guard) => match &*guard {
                GpuLookState::LiquidGlass(lg) => lg.pyramid_reallocs(),
            },
            Err(_) => 0,
        }
    }

    /// Current frame epoch.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.surfaces.epoch()
    }

    /// Target [`wgpu::TextureFormat`] this pipeline was initialised for.
    #[must_use]
    pub const fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Run frame-end maintenance at an explicit timestamp `now`:
    /// 1. Clears the per-frame prepared ledger.
    /// 2. Drops dead-`Weak` closed surfaces.
    /// 3. Polls ready GPU timestamp readbacks non-blockingly.
    /// 4. Evaluates `render.release_unused_after_s` / `render.keep_hidden_state` for every
    ///    live surface, releasing inactive GPU look state and backdrop textures.
    ///
    /// Returns the number of closed surfaces removed.
    pub fn trim_at(&mut self, now: Instant) -> usize {
        gpu::clear_frame_prepared();
        let closed = self.surfaces.trim();

        let surfaces_ref = &self.surfaces;
        let _ = self
            .timing
            .poll_completed(&self.gpu.device, false, |sample| {
                if let Some(surface) = surfaces_ref.surface_handle(sample.surface_key) {
                    surface.stats().record_gpu_ns(sample.gpu_ns);
                }
            });

        let policy = self.lifecycle_policy;
        let mut evicted = 0_u64;
        self.surfaces.for_each_live_mut(|key, surface, state| {
            let prewarmed_waiting = surface.prewarm_status() == PrewarmStatus::Ready
                && !surface.backdrop().has_backdrop()
                && surface.configured_look().is_gpu();
            if state.lifecycle.evaluate_trim(
                now,
                policy,
                state.has_gpu_state(),
                surface.configured_look(),
                surface.is_hidden(),
                prewarmed_waiting,
            ) {
                state.release_all_gpu_state();
                evicted = evicted.saturating_add(1);
                debug!(
                    surface.key = key,
                    surface.role = ?surface.role(),
                    look = surface.configured_look().as_str(),
                    hidden = surface.is_hidden(),
                    "released inactive GPU look state on trim"
                );
            }
        });
        self.look_evictions = self.look_evictions.saturating_add(evicted);
        closed
    }

    /// Apply a live-frame GPU error reported by [`gpu::FrameCheck::finish`] to `surface`,
    /// handling `R75-3` backdrop invalidation and `OutOfMemory` retry budgets (`render.retry.look_oom`).
    pub fn handle_frame_error(
        &mut self,
        surface: &GlassSurface,
        err: &GpuError,
        uploaded_this_frame: bool,
    ) {
        let now = Instant::now();
        let _ = gpu::take_surface_upload_invalidated(surface.key());
        self.fallbacks = self.fallbacks.saturating_add(1);
        if let Some(state) = self.surfaces.get_mut(surface.key()) {
            state.handle_gpu_error(surface, err, uploaded_this_frame, now);
        } else if uploaded_this_frame {
            surface.backdrop().mark_unusable();
            if err.kind() != GpuErrorKind::OutOfMemory {
                surface.mark_look_failed();
            }
        }
    }

    fn run_prewarm(
        &mut self,
        surface: &SurfaceHandle,
        device: &wgpu::Device,
        req: PrewarmRequest,
        effective_look: LookId,
    ) {
        let key = surface.key();
        let role = surface.role();
        let Some(state) = self.surfaces.get_mut(key) else {
            return;
        };
        if let Some(prev_kind) = state.prewarm_exhausted {
            warn!(surface.key = key, surface.role = ?role, "prewarm retry budget exhausted");
            surface.complete_prewarm(Err(prev_kind));
            return;
        }

        let need_alloc = state
            .backdrop
            .as_ref()
            .is_none_or(|b| b.size != req.size_px);
        if need_alloc {
            match gpu::scoped(device, || {
                let (tex, view) = create_backdrop_texture(device, req.size_px);
                NormalisedBackdrop {
                    _texture: tex,
                    view,
                    size: req.size_px,
                }
            }) {
                Ok(backdrop) => state.backdrop = Some(backdrop),
                Err(gpu_err) => {
                    warn!(surface.key = key, surface.role = ?role, error = %gpu_err, "prewarm backdrop alloc failed");
                    let kind = RenderError::from(gpu_err).kind();
                    if !state.prewarm_retry.consume_retry() {
                        state.prewarm_exhausted = Some(kind);
                    }
                    surface.complete_prewarm(Err(kind));
                    return;
                }
            }
        }

        let Some(backdrop) = state.backdrop.as_ref() else {
            return;
        };
        let scene = match surface.try_scene() {
            Ok(guard) => guard,
            Err(err) => {
                surface.complete_prewarm(Err(err.kind()));
                return;
            }
        };

        let clear_color = synthetic_clear_color(surface.base_tint());
        let outcome = create_and_validate_look(
            &self.gpu,
            self.format,
            &mut self.look_creates,
            effective_look,
            &backdrop.view,
            req.size_px,
            req.scale,
            &scene,
            Some(clear_color),
        );

        match outcome {
            Ok(look) => {
                state.look_state = Some(Mutex::new(look));
                state.lifecycle.mark_active(effective_look);
                state.frame_ready.store(false, Ordering::Release);
                surface.complete_prewarm(Ok(()));
            }
            Err(err) => {
                let kind = err.kind();
                if !state.prewarm_retry.consume_retry() {
                    state.prewarm_exhausted = Some(kind);
                }
                warn!(surface.key = key, surface.role = ?role, error = %err, "prewarm look validation failed");
                surface.complete_prewarm(Err(kind));
            }
        }
    }
}

impl Pipeline for OuroPipeline {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let gpu = Gpu {
            device: device.clone(),
            queue: queue.clone(),
            info: wgpu::AdapterInfo::new(wgpu::DeviceType::Other, wgpu::Backend::Vulkan),
            features: device.features(),
        };
        Self::with_gpu(gpu, format)
    }

    fn trim(&mut self) {
        let _ = self.trim_at(Instant::now());
    }
}

/// Per-frame `iced_wgpu` shader [`Primitive`] emitted once per surface by `GlassLayer`
/// (`CORE-001` §"How the bridge works").
#[derive(Clone)]
pub struct GlassPrimitive {
    surface: SurfaceHandle,
}

impl GlassPrimitive {
    /// Wrap a [`SurfaceHandle`] into a [`GlassPrimitive`] for this frame.
    ///
    /// ```
    /// use ouro_render::looks::LookId;
    /// use ouro_render::pipeline::GlassPrimitive;
    /// use ouro_render::{Appearance, GlassScene, GlassSurface};
    ///
    /// let surface = GlassSurface::new(
    ///     1,
    ///     None,
    ///     LookId::LiquidGlass,
    ///     GlassScene::new(Appearance::default(), true, false),
    /// );
    /// let prim = GlassPrimitive::new(surface);
    /// assert_eq!(prim.surface().key(), 1);
    /// ```
    #[must_use]
    pub const fn new(surface: SurfaceHandle) -> Self {
        Self { surface }
    }

    /// Access the underlying [`SurfaceHandle`].
    #[must_use]
    pub const fn surface(&self) -> &SurfaceHandle {
        &self.surface
    }
}

/// Manual [`fmt::Debug`] because `liquid_rust::Scene` does not implement `Debug`
/// (`CORE-001` §"GlassScene").
impl fmt::Debug for GlassPrimitive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlassPrimitive")
            .field("key", &self.surface.key())
            .field("role", &self.surface.role())
            .field("configured_look", &self.surface.configured_look())
            .field("effective_look", &self.surface.effective_look())
            .finish()
    }
}

impl Primitive for GlassPrimitive {
    type Pipeline = OuroPipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        let prep_start = Instant::now();
        let key = self.surface.key();
        let role = self.surface.role();
        let phys = viewport.physical_size();
        let target_size_px = (phys.width, phys.height);
        let scale = viewport.scale_factor();

        let oom_max = pipeline.oom_max_retries;
        let oom_cooldown = pipeline.oom_cooldown;
        let prewarm_max = pipeline.prewarm_max_retries;
        let normalise_ref = &pipeline.normalise;

        let Some(state) = pipeline.surfaces.begin_prepare(&self.surface, || {
            SurfaceGpuState::new(device, normalise_ref, oom_max, oom_cooldown, prewarm_max)
        }) else {
            return;
        };
        state.frame_ready.store(false, Ordering::Release);

        if gpu::take_surface_upload_invalidated(key) {
            state.clear_gpu_backdrops();
        }

        let effective_look = self.surface.effective_look();
        if !effective_look.is_gpu() {
            if state
                .lifecycle
                .last_active_look()
                .is_some_and(LookId::is_gpu)
            {
                pipeline.look_switches = pipeline.look_switches.saturating_add(1);
                state.lifecycle.mark_active(effective_look);
            }
            return;
        }

        let now = Instant::now();
        if state.oom_retry.is_session_failed() || state.oom_retry.is_cooling_down(now) {
            return;
        }

        if let Some(req) = self.surface.prewarm_request() {
            pipeline.run_prewarm(&self.surface, device, req, effective_look);
            return;
        }

        if !is_drawable_size(target_size_px, *bounds, scale) {
            trace!(
                surface.key = key,
                size_px = ?target_size_px,
                scale,
                "skipping GPU work for 0x0 or invalid surface size"
            );
            return;
        }

        let armed = gpu::is_frame_check_armed();
        let Some(capture_uploaded) = state.prepare_backdrop(
            &self.surface,
            &pipeline.normalise,
            device,
            queue,
            target_size_px,
            scale,
            effective_look,
            armed,
            now,
            &mut pipeline.fallbacks,
        ) else {
            return;
        };

        let Some(backdrop) = state.backdrop.as_ref() else {
            return;
        };

        let scene = match self.surface.try_scene() {
            Ok(guard) => guard,
            Err(err) => {
                error!(
                    surface.key = key,
                    surface.role = ?role,
                    look = effective_look.as_str(),
                    error = %err,
                    "scene mutex poisoned in prepare; falling back to solid"
                );
                self.surface.mark_look_failed();
                pipeline.fallbacks = pipeline.fallbacks.saturating_add(1);
                return;
            }
        };

        let needs_look_create = match state.look_state.as_ref() {
            Some(mutex) => match mutex.lock() {
                Ok(guard) => guard.id() != effective_look,
                Err(_) => true,
            },
            None => true,
        };
        if needs_look_create {
            match create_and_validate_look(
                &pipeline.gpu,
                pipeline.format,
                &mut pipeline.look_creates,
                effective_look,
                &backdrop.view,
                target_size_px,
                scale,
                &scene,
                None,
            ) {
                Ok(created) => {
                    if state
                        .lifecycle
                        .last_active_look()
                        .is_some_and(|prev| prev != effective_look)
                    {
                        pipeline.look_switches = pipeline.look_switches.saturating_add(1);
                    }
                    state.look_state = Some(Mutex::new(created));
                }
                Err(err) => {
                    if err.kind() == RenderErrorKind::GpuOutOfMemory {
                        state.handle_gpu_error(
                            &self.surface,
                            &GpuError::out_of_memory(err.to_string()),
                            capture_uploaded,
                            now,
                        );
                    } else {
                        error!(
                            surface.key = key,
                            surface.role = ?role,
                            look = effective_look.as_str(),
                            error = %err,
                            "GPU look creation or validation failed; falling back to solid"
                        );
                        self.surface.mark_look_failed();
                    }
                    pipeline.fallbacks = pipeline.fallbacks.saturating_add(1);
                    return;
                }
            }
        }

        #[cfg(feature = "fault-injection")]
        let frame_size_px =
            if crate::fault::active_fault() == crate::config::DevFault::LookLiveCreate {
                crate::fault::oversized_live_create_size(device)
            } else {
                target_size_px
            };
        #[cfg(not(feature = "fault-injection"))]
        let frame_size_px = target_size_px;

        let frame_input = FrameInput {
            backdrop: &backdrop.view,
            size_px: frame_size_px,
            scale,
            content_changed: state.pending_normalise.load(Ordering::Acquire),
        };

        if let Some(mutex) = state.look_state.as_ref() {
            match mutex.lock() {
                Ok(mut look) => {
                    if let Err(err) = look.prepare(&pipeline.gpu, &frame_input, &scene) {
                        error!(
                            surface.key = key,
                            surface.role = ?role,
                            look = effective_look.as_str(),
                            error = %err,
                            "GPU look prepare failed; falling back to solid"
                        );
                        self.surface.mark_look_failed();
                        pipeline.fallbacks = pipeline.fallbacks.saturating_add(1);
                        return;
                    }
                }
                Err(_) => {
                    error!(
                        surface.key = key,
                        surface.role = ?role,
                        look = effective_look.as_str(),
                        "look state mutex poisoned in prepare; falling back to solid"
                    );
                    self.surface.mark_look_failed();
                    pipeline.fallbacks = pipeline.fallbacks.saturating_add(1);
                    return;
                }
            }
        }

        state.lifecycle.mark_active(effective_look);
        state.frame_size_px = frame_size_px;
        state.frame_scale = scale;
        state.frame_ready.store(true, Ordering::Release);
        gpu::record_frame_prepared(&self.surface, capture_uploaded);
        trace!(
            surface.key = key,
            span = "render.prepare",
            prepare_us = prep_start.elapsed().as_micros(),
            content_changed = frame_input.content_changed,
            "prepared GPU look frame"
        );
    }

    fn draw(&self, _pipeline: &Self::Pipeline, _render_pass: &mut wgpu::RenderPass<'_>) -> bool {
        false
    }

    fn render(
        &self,
        pipeline: &Self::Pipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        _clip_bounds: &Rectangle<u32>,
    ) {
        let key = self.surface.key();
        let Some(state) = pipeline.surfaces.get(key) else {
            return;
        };
        if !state.frame_ready.swap(false, Ordering::AcqRel)
            || state.frame_size_px.0 == 0
            || state.frame_size_px.1 == 0
        {
            return;
        }
        let Some(backdrop) = state.backdrop.as_ref() else {
            return;
        };
        let scene = match self.surface.try_scene() {
            Ok(guard) => guard,
            Err(err) => {
                error!(
                    surface.key = key,
                    surface.role = ?self.surface.role(),
                    error = %err,
                    "scene mutex poisoned in render; falling back to solid"
                );
                self.surface.mark_look_failed();
                return;
            }
        };

        let start = Instant::now();
        let content_changed = state.pending_normalise.swap(false, Ordering::AcqRel);
        if content_changed && let Some(bg) = state.normalise_bind_group.as_ref() {
            pipeline.normalise.encode(encoder, &backdrop.view, bg);
        }

        let frame_input = FrameInput {
            backdrop: &backdrop.view,
            size_px: state.frame_size_px,
            scale: state.frame_scale,
            content_changed,
        };

        let timing_slot = pipeline.timing.begin_frame(key, encoder);

        if let Some(mutex) = state.look_state.as_ref() {
            match mutex.lock() {
                Ok(mut look) => {
                    look.encode(&pipeline.gpu, encoder, target, &frame_input, &scene);
                }
                Err(_) => {
                    error!(
                        surface.key = key,
                        surface.role = ?self.surface.role(),
                        "look state mutex poisoned in render; falling back to solid"
                    );
                    self.surface.mark_look_failed();
                    return;
                }
            }
        }

        if let Some(slot) = timing_slot {
            pipeline.timing.end_frame(slot, encoder);
        }

        #[cfg(feature = "fault-injection")]
        if crate::fault::active_fault() == crate::config::DevFault::LookEncodeLive {
            crate::fault::inject_incompatible_encode_error(
                &pipeline.gpu.device,
                encoder,
                target,
                pipeline.format,
                "ouro-fault-look-encode-live",
            );
        }

        let encode_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.surface.stats().record_frame(encode_ns, 0);
        trace!(
            surface.key = key,
            span = "render.encode",
            look = self.surface.effective_look().as_str(),
            encode_us = encode_ns / 1_000,
            gpu_us = self.surface.stats().last_gpu_ns() / 1_000,
            content_changed,
            "encoded GPU look frame"
        );
    }
}
