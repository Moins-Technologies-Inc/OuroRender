//! Per-surface GPU state and backdrop upload/normalisation helpers owned by
//! [`crate::pipeline::OuroPipeline`].

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use tracing::{debug, error, warn};

use crate::error::{GpuError, GpuErrorKind, RenderErrorKind};
use crate::gpu::{self, OomRetryState, PrewarmRetryState};
use crate::lifecycle::SurfaceLifecycle;
use crate::looks::{GpuLookState, LookId};
use crate::normalise::{NormalisePass, NormaliseUniforms, needs_renormalise, upload_damage_rects};
use crate::surface::{BaseTint, GlassSurface};
use crate::validation::{
    NormalisedBackdrop, RawBackdrop, create_backdrop_texture, create_raw_texture,
};

pub(crate) struct SurfaceGpuState {
    pub(crate) raw: Option<RawBackdrop>,
    pub(crate) backdrop: Option<NormalisedBackdrop>,
    pub(crate) normalise_uniform_buf: wgpu::Buffer,
    pub(crate) normalise_bind_group: Option<wgpu::BindGroup>,
    pub(crate) last_base_tint: Option<BaseTint>,
    pub(crate) last_scale: f32,
    pub(crate) uploaded_generation: Option<u64>,
    pub(crate) pending_normalise: AtomicBool,
    pub(crate) frame_ready: AtomicBool,
    pub(crate) frame_size_px: (u32, u32),
    pub(crate) frame_scale: f32,
    pub(crate) look_state: Option<Mutex<GpuLookState>>,
    pub(crate) oom_retry: OomRetryState,
    pub(crate) prewarm_retry: PrewarmRetryState,
    pub(crate) prewarm_exhausted: Option<RenderErrorKind>,
    pub(crate) lifecycle: SurfaceLifecycle,
}

impl SurfaceGpuState {
    pub(crate) fn new(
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
            lifecycle: SurfaceLifecycle::new(),
        }
    }

    pub(crate) fn has_gpu_state(&self) -> bool {
        self.look_state.is_some() || self.raw.is_some() || self.backdrop.is_some()
    }

    pub(crate) fn clear_gpu_backdrops(&mut self) {
        self.raw = None;
        self.backdrop = None;
        self.normalise_bind_group = None;
        self.uploaded_generation = None;
        self.pending_normalise.store(false, Ordering::Release);
    }

    pub(crate) fn release_all_gpu_state(&mut self) {
        self.look_state = None;
        self.clear_gpu_backdrops();
        self.frame_ready.store(false, Ordering::Release);
    }

    pub(crate) fn invalidate_backdrop_r75_3(&mut self, surface: &GlassSurface) {
        self.clear_gpu_backdrops();
        surface.backdrop().mark_unusable();
    }

    pub(crate) fn handle_gpu_error(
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

    /// Upload any pending capture frame and prepare the normalise pass uniforms/targets.
    ///
    /// Returns `Some(capture_uploaded)` when the backdrop is ready for look preparation,
    /// or `None` when the frame should abort (no raw backdrop yet, or an error occurred).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_backdrop(
        &mut self,
        surface: &GlassSurface,
        normalise: &NormalisePass,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_size_px: (u32, u32),
        scale: f32,
        effective_look: LookId,
        armed: bool,
        now: Instant,
        fallbacks: &mut u64,
    ) -> Option<bool> {
        let key = surface.key();
        let role = surface.role();
        let mut capture_uploaded = false;
        match surface.backdrop().take_pending() {
            Ok(Some((mut frame, generation))) => {
                let force_full = self.uploaded_generation.is_none();
                let upload_op = || {
                    if !frame.src.is_empty() {
                        let raw_size = (frame.src.w, frame.src.h);
                        let raw_fmt = frame.format;
                        let needs_realloc = force_full
                            || self
                                .raw
                                .as_ref()
                                .is_none_or(|r| r.size != raw_size || r.format != raw_fmt);
                        if needs_realloc {
                            let (tex, view) = create_raw_texture(device, raw_size, raw_fmt);
                            self.normalise_bind_group = Some(normalise.create_bind_group(
                                device,
                                &view,
                                &self.normalise_uniform_buf,
                            ));
                            self.raw = Some(RawBackdrop {
                                texture: tex,
                                view,
                                size: raw_size,
                                format: raw_fmt,
                                transform: frame.transform,
                                generation,
                            });
                        }
                        if let Some(raw) = self.raw.as_mut() {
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
                            self.uploaded_generation = Some(generation);
                            capture_uploaded = true;
                        }
                    }
                    drop(frame);
                };

                if armed {
                    upload_op();
                } else if let Err(gpu_err) = gpu::scoped(device, upload_op) {
                    self.handle_gpu_error(surface, &gpu_err, true, now);
                    *fallbacks = fallbacks.saturating_add(1);
                    return None;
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
                surface.mark_look_failed();
                *fallbacks = fallbacks.saturating_add(1);
                return None;
            }
        }

        let raw = self.raw.as_ref()?;
        let current_tint = surface.base_tint();
        let current_backdrop_size = self.backdrop.as_ref().map(|b| b.size);
        if needs_renormalise(
            capture_uploaded,
            current_backdrop_size,
            target_size_px,
            self.last_base_tint,
            current_tint,
            self.last_scale,
            scale,
        ) {
            let mut norm_op = || {
                if current_backdrop_size != Some(target_size_px) {
                    let (tex, view) = create_backdrop_texture(device, target_size_px);
                    self.backdrop = Some(NormalisedBackdrop {
                        _texture: tex,
                        view,
                        size: target_size_px,
                    });
                }
                if self.normalise_bind_group.is_none() {
                    self.normalise_bind_group = Some(normalise.create_bind_group(
                        device,
                        &raw.view,
                        &self.normalise_uniform_buf,
                    ));
                }
                let uniforms = NormaliseUniforms::new(raw.transform, current_tint, scale);
                queue.write_buffer(&self.normalise_uniform_buf, 0, &uniforms.to_bytes());
                self.last_base_tint = current_tint;
                self.last_scale = scale;
                self.pending_normalise.store(true, Ordering::Release);
            };
            if armed {
                norm_op();
            } else if let Err(gpu_err) = gpu::scoped(device, norm_op) {
                self.handle_gpu_error(surface, &gpu_err, capture_uploaded, now);
                *fallbacks = fallbacks.saturating_add(1);
                return None;
            }
        }

        self.backdrop.as_ref()?;
        Some(capture_uploaded)
    }
}
