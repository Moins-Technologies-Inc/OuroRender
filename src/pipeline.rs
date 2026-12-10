//! `iced_wgpu` shader-primitive bridge (`OuroPipeline`, `GlassPrimitive`, `SurfaceRegistry`;
//! `CORE-001` §"How the bridge works", §"Per-surface state", Slice 4 fault isolation & pre-warm).

use core::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use iced_core::Rectangle;
use iced_wgpu::graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};
use tracing::{debug, error, trace, warn};

use crate::config::RenderConfig;
use crate::error::{GpuError, GpuErrorKind, RenderError, RenderErrorKind};
use crate::gpu::{self, OomRetryState, PrewarmRetryState};
use crate::looks::{FrameInput, Gpu, GpuLookState, LookId};
use crate::normalise::{NormalisePass, NormaliseUniforms, needs_renormalise, upload_damage_rects};
pub use crate::registry::{INITIAL_SURFACE_CAPACITY, SurfaceRegistry};
use crate::surface::{BaseTint, GlassSurface, PrewarmRequest, SurfaceHandle, SurfaceKey};
use crate::validation::{
    NormalisedBackdrop, RawBackdrop, create_and_validate_look, create_backdrop_texture,
    create_raw_texture, synthetic_clear_color,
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

struct SurfaceGpuState {
    raw: Option<RawBackdrop>,
    backdrop: Option<NormalisedBackdrop>,
    normalise_uniform_buf: wgpu::Buffer,
    normalise_bind_group: Option<wgpu::BindGroup>,
    last_base_tint: Option<BaseTint>,
    last_scale: f32,
    uploaded_generation: Option<u64>,
    pending_normalise: AtomicBool,
    frame_ready: AtomicBool,
    frame_size_px: (u32, u32),
    frame_scale: f32,
    look_state: Option<Mutex<GpuLookState>>,
    oom_retry: OomRetryState,
    prewarm_retry: PrewarmRetryState,
    prewarm_exhausted: Option<RenderErrorKind>,
}

impl SurfaceGpuState {
    fn new(
        device: &wgpu::Device,
        normalise: &NormalisePass,
        oom_max: u8,
        oom_cooldown: Duration,
        prewarm_max: u8,
    ) -> Self {
        Self {
            raw: None,
            backdrop: None,
            normalise_uniform_buf: normalise.create_uniform_buffer(device),
            normalise_bind_group: None,
            last_base_tint: None,
            last_scale: 0.0,
            uploaded_generation: None,
            pending_normalise: AtomicBool::new(false),
            frame_ready: AtomicBool::new(false),
            frame_size_px: (0, 0),
            frame_scale: 1.0,
            look_state: None,
            oom_retry: OomRetryState::new(oom_max, oom_cooldown),
            prewarm_retry: PrewarmRetryState::new(prewarm_max),
            prewarm_exhausted: None,
        }
    }

    fn clear_gpu_backdrops(&mut self) {
        self.raw = None;
        self.backdrop = None;
        self.normalise_bind_group = None;
        self.uploaded_generation = None;
        self.pending_normalise.store(false, Ordering::Release);
    }

    fn invalidate_backdrop_r75_3(&mut self, surface: &GlassSurface) {
        self.clear_gpu_backdrops();
        surface.backdrop().mark_unusable();
    }

    fn handle_gpu_error(
        &mut self,
        surface: &GlassSurface,
        err: &GpuError,
        uploaded_this_frame: bool,
        now: Instant,
    ) {
        if uploaded_this_frame {
            self.invalidate_backdrop_r75_3(surface);
        }
        if err.kind() == GpuErrorKind::OutOfMemory {
            self.look_state = None;
            let exhausted = self.oom_retry.record_oom(now);
            warn!(
                surface.key = surface.key(),
                surface.role = ?surface.role(),
                look = surface.configured_look().as_str(),
                retries_used = self.oom_retry.retries_used(),
                exhausted,
                error = %err,
                "GPU out of memory; dropping look state and falling back to solid"
            );
            if exhausted {
                surface.mark_look_failed();
            }
        } else {
            surface.mark_look_failed();
        }
    }
}

/// Shared `iced_wgpu` shader [`Pipeline`] owning the normalise pass and per-surface GPU state
/// (`CORE-001` §"How the bridge works").
pub struct OuroPipeline {
    gpu: Gpu,
    format: wgpu::TextureFormat,
    normalise: NormalisePass,
    surfaces: SurfaceRegistry<SurfaceGpuState>,
    oom_max_retries: u8,
    oom_cooldown: Duration,
    prewarm_max_retries: u8,
    look_creates: u64,
}

impl fmt::Debug for OuroPipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OuroPipeline")
            .field("format", &self.format)
            .field("surfaces", &self.surfaces)
            .field("look_creates", &self.look_creates)
            .finish()
    }
}

impl OuroPipeline {
    /// Construct an [`OuroPipeline`] from an explicit [`Gpu`] bundle using default retry config.
    #[must_use]
    pub fn with_gpu(gpu: Gpu, format: wgpu::TextureFormat) -> Self {
        Self::with_config(gpu, format, &RenderConfig::default())
    }

    /// Construct an [`OuroPipeline`] from an explicit [`Gpu`] bundle and [`RenderConfig`].
    #[must_use]
    pub fn with_config(gpu: Gpu, format: wgpu::TextureFormat, config: &RenderConfig) -> Self {
        Self::with_retry_budget(
            gpu,
            format,
            *config.retry().look_oom(),
            Duration::from_secs(u64::from(*config.release_unused_after_s())),
            *config.retry().prewarm(),
        )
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
        Self {
            gpu,
            format,
            normalise,
            surfaces: SurfaceRegistry::new(),
            oom_max_retries,
            oom_cooldown,
            prewarm_max_retries,
            look_creates: 0,
        }
    }

    /// Number of surfaces currently tracked by this pipeline.
    #[must_use]
    pub fn surface_count(&self) -> usize {
        self.surfaces.len()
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
        gpu::clear_frame_prepared();
        let _ = self.surfaces.trim();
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
        let mut capture_uploaded = false;
        match self.surface.backdrop().take_pending() {
            Ok(Some((mut frame, generation))) => {
                let force_full = state.uploaded_generation.is_none();
                let upload_op = || {
                    if !frame.src.is_empty() {
                        let raw_size = (frame.src.w, frame.src.h);
                        let raw_fmt = frame.format;
                        let needs_realloc = force_full
                            || state
                                .raw
                                .as_ref()
                                .is_none_or(|r| r.size != raw_size || r.format != raw_fmt);
                        if needs_realloc {
                            let (tex, view) = create_raw_texture(device, raw_size, raw_fmt);
                            state.normalise_bind_group =
                                Some(pipeline.normalise.create_bind_group(
                                    device,
                                    &view,
                                    &state.normalise_uniform_buf,
                                ));
                            state.raw = Some(RawBackdrop {
                                texture: tex,
                                view,
                                size: raw_size,
                                format: raw_fmt,
                                transform: frame.transform,
                                generation,
                            });
                        }
                        if let Some(raw) = state.raw.as_mut() {
                            raw.transform = frame.transform;
                            raw.generation = generation;
                            let bytes =
                                upload_damage_rects(queue, &raw.texture, &mut frame, needs_realloc);
                            debug!(
                                surface.key = key,
                                generation,
                                bytes,
                                damage_rects = frame.damage.as_slice().len(),
                                full = needs_realloc,
                                "uploaded backdrop capture to raw texture"
                            );
                            state.uploaded_generation = Some(generation);
                            capture_uploaded = true;
                        }
                    }
                    drop(frame);
                };

                if armed {
                    upload_op();
                } else if let Err(gpu_err) = gpu::scoped(device, upload_op) {
                    state.handle_gpu_error(&self.surface, &gpu_err, true, now);
                    return;
                }
            }
            Ok(None) => {}
            Err(err) => {
                error!(
                    surface.key = key,
                    surface.role = ?role,
                    look = effective_look.as_str(),
                    error = %err,
                    "backdrop slot mutex poisoned; falling back to solid"
                );
                self.surface.mark_look_failed();
                return;
            }
        }

        let Some(raw) = state.raw.as_ref() else {
            return;
        };

        let current_tint = self.surface.base_tint();
        let current_backdrop_size = state.backdrop.as_ref().map(|b| b.size);
        if needs_renormalise(
            capture_uploaded,
            current_backdrop_size,
            target_size_px,
            state.last_base_tint,
            current_tint,
            state.last_scale,
            scale,
        ) {
            let mut norm_op = || {
                if current_backdrop_size != Some(target_size_px) {
                    let (tex, view) = create_backdrop_texture(device, target_size_px);
                    state.backdrop = Some(NormalisedBackdrop {
                        _texture: tex,
                        view,
                        size: target_size_px,
                    });
                }
                if state.normalise_bind_group.is_none() {
                    state.normalise_bind_group = Some(pipeline.normalise.create_bind_group(
                        device,
                        &raw.view,
                        &state.normalise_uniform_buf,
                    ));
                }
                let uniforms = NormaliseUniforms::new(raw.transform, current_tint, scale);
                queue.write_buffer(&state.normalise_uniform_buf, 0, &uniforms.to_bytes());
                state.last_base_tint = current_tint;
                state.last_scale = scale;
                state.pending_normalise.store(true, Ordering::Release);
            };
            if armed {
                norm_op();
            } else if let Err(gpu_err) = gpu::scoped(device, norm_op) {
                state.handle_gpu_error(&self.surface, &gpu_err, capture_uploaded, now);
                return;
            }
        }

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
                Ok(created) => state.look_state = Some(Mutex::new(created)),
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
                    return;
                }
            }
        }

        state.frame_size_px = frame_size_px;
        state.frame_scale = scale;
        state.frame_ready.store(true, Ordering::Release);
        gpu::record_frame_prepared(&self.surface, capture_uploaded);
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
    }
}
