//! `iced_wgpu` shader-primitive bridge (`OuroPipeline`, `GlassPrimitive`, `SurfaceRegistry`;
//! `CORE-001` §"How the bridge works", §"Per-surface state").

use core::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

use iced_core::Rectangle;
use iced_wgpu::graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};
use ouro_capture::{PixelFormat, Transform};
use tracing::{debug, error, trace, warn};

use crate::looks::{FrameInput, Gpu, GpuLookState};
use crate::normalise::{
    BACKDROP_FORMAT, NormalisePass, NormaliseUniforms, needs_renormalise, raw_texture_format,
    upload_damage_rects,
};
use crate::surface::{BaseTint, GlassSurface, SurfaceHandle, SurfaceKey};

/// Initial preallocated capacity of per-surface state storage (`CORE-001` §"How the bridge works").
pub const INITIAL_SURFACE_CAPACITY: usize = 16;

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

struct RegistryEntry<T> {
    key: SurfaceKey,
    surface: Weak<GlassSurface>,
    last_epoch: u64,
    value: T,
}

/// Preallocated linear-search per-surface registry with epoch duplicate detection and
/// dead-[`Weak`] trimming (`CORE-001` §"Per-surface state").
///
/// Used directly by [`OuroPipeline`] and exercised hermetically on CPU in unit tests.
pub struct SurfaceRegistry<T> {
    entries: Vec<RegistryEntry<T>>,
    epoch: u64,
    duplicate_primitives: u64,
    duplicate_warned: bool,
}

impl<T> fmt::Debug for SurfaceRegistry<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SurfaceRegistry")
            .field("len", &self.entries.len())
            .field("capacity", &self.entries.capacity())
            .field("epoch", &self.epoch)
            .field("duplicate_primitives", &self.duplicate_primitives)
            .finish()
    }
}

impl<T> Default for SurfaceRegistry<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> SurfaceRegistry<T> {
    /// Create a new registry preallocated with [`INITIAL_SURFACE_CAPACITY`] slots.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::with_capacity(INITIAL_SURFACE_CAPACITY),
            epoch: 1,
            duplicate_primitives: 0,
            duplicate_warned: false,
        }
    }

    /// Preallocated slot capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.entries.capacity()
    }

    /// Number of tracked surfaces currently alive in the registry.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// `true` when no surfaces are tracked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Current frame epoch (incremented on every [`Self::trim`]).
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Total count of duplicate primitives rejected in the same epoch
    /// (`render.duplicate_primitive`).
    #[must_use]
    pub const fn duplicate_primitives(&self) -> u64 {
        self.duplicate_primitives
    }

    /// `true` once the warn-once duplicate-primitive diagnostic has fired.
    #[must_use]
    pub const fn duplicate_warned(&self) -> bool {
        self.duplicate_warned
    }

    /// Look up a surface's stored state by [`SurfaceKey`].
    #[must_use]
    pub fn get(&self, key: SurfaceKey) -> Option<&T> {
        self.entries.iter().find(|e| e.key == key).map(|e| &e.value)
    }

    /// Mutably look up a surface's stored state by [`SurfaceKey`].
    #[must_use]
    pub fn get_mut(&mut self, key: SurfaceKey) -> Option<&mut T> {
        self.entries
            .iter_mut()
            .find(|e| e.key == key)
            .map(|e| &mut e.value)
    }

    /// Look up or insert state for `surface` without advancing or checking the epoch.
    pub fn get_or_insert(
        &mut self,
        surface: &SurfaceHandle,
        make: impl FnOnce() -> T,
    ) -> (usize, &mut T) {
        let key = surface.key();
        let pos = if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            pos
        } else {
            self.entries.push(RegistryEntry {
                key,
                surface: Arc::downgrade(surface),
                last_epoch: 0,
                value: make(),
            });
            self.entries.len().saturating_sub(1)
        };
        match self.entries.get_mut(pos) {
            Some(entry) => {
                entry.surface = Arc::downgrade(surface);
                (pos, &mut entry.value)
            }
            None => unreachable!(),
        }
    }

    /// Begin preparing `surface` for the current epoch.
    ///
    /// Returns `None` if `surface` was already prepared in the current epoch (incrementing
    /// `render.duplicate_primitive` and logging a warn-once message).
    pub fn begin_prepare(
        &mut self,
        surface: &SurfaceHandle,
        make: impl FnOnce() -> T,
    ) -> Option<&mut T> {
        let key = surface.key();
        let pos = if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            pos
        } else {
            self.entries.push(RegistryEntry {
                key,
                surface: Arc::downgrade(surface),
                last_epoch: 0,
                value: make(),
            });
            self.entries.len().saturating_sub(1)
        };

        let entry = self.entries.get_mut(pos)?;
        if entry.last_epoch == self.epoch {
            self.duplicate_primitives = self.duplicate_primitives.saturating_add(1);
            if !self.duplicate_warned {
                self.duplicate_warned = true;
                warn!(
                    surface.key = key,
                    surface.role = ?surface.role(),
                    reason = "duplicate_primitive",
                    count = self.duplicate_primitives,
                    "duplicate glass primitive for surface in same frame; skipping"
                );
            }
            return None;
        }
        entry.last_epoch = self.epoch;
        entry.surface = Arc::downgrade(surface);
        Some(&mut entry.value)
    }

    /// Advance the frame epoch and drop every entry whose [`Weak<GlassSurface>`] no longer
    /// upgrades. Returns the number of released entries.
    pub fn trim(&mut self) -> usize {
        let next = self.epoch.wrapping_add(1);
        self.epoch = if next == 0 { 1 } else { next };

        let before = self.entries.len();
        self.entries.retain(|entry| {
            let alive = entry.surface.upgrade().is_some();
            if !alive {
                debug!(
                    surface.key = entry.key,
                    "releasing closed surface GPU state on trim"
                );
            }
            alive
        });
        before.saturating_sub(self.entries.len())
    }
}

struct RawBackdrop {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: (u32, u32),
    format: PixelFormat,
    transform: Transform,
    generation: u64,
}

struct NormalisedBackdrop {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: (u32, u32),
}

struct SurfaceGpuState {
    raw: Option<RawBackdrop>,
    backdrop: Option<NormalisedBackdrop>,
    normalise_uniform_buf: wgpu::Buffer,
    normalise_bind_group: Option<wgpu::BindGroup>,
    last_base_tint: Option<BaseTint>,
    last_scale: f32,
    pending_normalise: AtomicBool,
    frame_ready: AtomicBool,
    frame_size_px: (u32, u32),
    frame_scale: f32,
    look_state: Option<Mutex<GpuLookState>>,
}

impl SurfaceGpuState {
    fn new(device: &wgpu::Device, normalise: &NormalisePass) -> Self {
        Self {
            raw: None,
            backdrop: None,
            normalise_uniform_buf: normalise.create_uniform_buffer(device),
            normalise_bind_group: None,
            last_base_tint: None,
            last_scale: 0.0,
            pending_normalise: AtomicBool::new(false),
            frame_ready: AtomicBool::new(false),
            frame_size_px: (0, 0),
            frame_scale: 1.0,
            look_state: None,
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
}

impl fmt::Debug for OuroPipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OuroPipeline")
            .field("format", &self.format)
            .field("surfaces", &self.surfaces)
            .finish()
    }
}

impl OuroPipeline {
    /// Construct an [`OuroPipeline`] from an explicit [`Gpu`] bundle (used by standalone tests
    /// and custom runners that already hold [`wgpu::AdapterInfo`]).
    #[must_use]
    pub fn with_gpu(gpu: Gpu, format: wgpu::TextureFormat) -> Self {
        let normalise = NormalisePass::new(&gpu.device);
        Self {
            gpu,
            format,
            normalise,
            surfaces: SurfaceRegistry::new(),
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

        let Some(state) = pipeline.surfaces.begin_prepare(&self.surface, || {
            SurfaceGpuState::new(device, &pipeline.normalise)
        }) else {
            return;
        };
        state.frame_ready.store(false, Ordering::Release);

        if !is_drawable_size(target_size_px, *bounds, scale) {
            trace!(
                surface.key = key,
                size_px = ?target_size_px,
                scale,
                "skipping GPU work for 0x0 or invalid surface size"
            );
            return;
        }

        let effective_look = self.surface.effective_look();
        if !effective_look.is_gpu() {
            return;
        }

        // Upload pending capture damage rects (if any) and drop the lease immediately.
        let mut capture_uploaded = false;
        match self.surface.backdrop().take_pending() {
            Ok(Some((mut frame, generation))) => {
                if !frame.src.is_empty() {
                    let raw_size = (frame.src.w, frame.src.h);
                    let raw_fmt = frame.format;
                    let needs_realloc = state
                        .raw
                        .as_ref()
                        .is_none_or(|r| r.size != raw_size || r.format != raw_fmt);
                    if needs_realloc {
                        let tex = device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("ouro-raw-backdrop"),
                            size: wgpu::Extent3d {
                                width: raw_size.0,
                                height: raw_size.1,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: raw_texture_format(raw_fmt),
                            usage: wgpu::TextureUsages::TEXTURE_BINDING
                                | wgpu::TextureUsages::COPY_DST,
                            view_formats: &[],
                        });
                        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                        state.normalise_bind_group = Some(pipeline.normalise.create_bind_group(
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
                        capture_uploaded = true;
                    }
                }
                drop(frame);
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
        let do_normalise = needs_renormalise(
            capture_uploaded,
            current_backdrop_size,
            target_size_px,
            state.last_base_tint,
            current_tint,
            state.last_scale,
            scale,
        );

        if do_normalise {
            if current_backdrop_size != Some(target_size_px) {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("ouro-backdrop"),
                    size: wgpu::Extent3d {
                        width: target_size_px.0,
                        height: target_size_px.1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: BACKDROP_FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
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
            match GpuLookState::new(effective_look, &pipeline.gpu, pipeline.format) {
                Ok(created) => {
                    state.look_state = Some(Mutex::new(created));
                }
                Err(err) => {
                    error!(
                        surface.key = key,
                        surface.role = ?role,
                        look = effective_look.as_str(),
                        error = %err,
                        "GPU look creation failed; falling back to solid"
                    );
                    self.surface.mark_look_failed();
                    return;
                }
            }
        }

        let frame_input = FrameInput {
            backdrop: &backdrop.view,
            size_px: target_size_px,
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

        state.frame_size_px = target_size_px;
        state.frame_scale = scale;
        state.frame_ready.store(true, Ordering::Release);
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

        let encode_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.surface.stats().record_frame(encode_ns, 0);
    }
}
