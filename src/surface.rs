//! Per-surface render state (`GlassSurface`, `SurfaceHandle`, `BaseTint`, `PrewarmStatus`,
//! `SurfaceStats`; `CORE-001` §"Standard API").

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use liquid_rust::{Color, Rect};
use ouro_theme::SurfaceRole;

use crate::backdrop::BackdropSlot;
use crate::error::{RenderError, RenderErrorKind};
use crate::gpu;
use crate::looks::LookId;
use crate::scene::GlassScene;

/// Process-unique identifier assigned to each surface by `ouro-ui`.
pub type SurfaceKey = u64;

/// Shared reference-counted handle to a [`GlassSurface`], cloned into each frame's primitive.
pub type SurfaceHandle = Arc<GlassSurface>;

/// Panel background tint drawn first by `solid` and composited into the backdrop by the
/// GPU normalise pass (`CORE-001` §"Standard API", `CORE-006` `ui.glass.panel_background = tinted`).
///
/// ```
/// use ouro_render::{BaseTint, Color, Rect};
///
/// let tint = BaseTint {
///     rect: Rect::new(0.0, 0.0, 840.0, 1280.0),
///     radius: 19.0,
///     color: Color::hex(0x171918).with_alpha(0.90),
/// };
/// assert_eq!(tint.radius, 19.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaseTint {
    /// Logical panel bounds.
    pub rect: Rect,
    /// Corner radius in logical points (`glass.panel.radius`).
    pub radius: f32,
    /// Tint colour (`glass.panel.fallback`).
    pub color: Color,
}

/// Outcome state machine of [`GlassSurface::prewarm`].
///
/// ```
/// use ouro_render::PrewarmStatus;
/// use ouro_render::error::RenderErrorKind;
///
/// assert_eq!(PrewarmStatus::Pending, PrewarmStatus::Pending);
/// assert_ne!(PrewarmStatus::Ready, PrewarmStatus::Failed(RenderErrorKind::GpuValidation));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrewarmStatus {
    /// Pre-warm has not yet completed (or is armed for the next frame).
    Pending,
    /// Pre-warm validation frame succeeded; GPU look state is allocated and ready.
    Ready,
    /// Pre-warm failed with the recorded error category; surface falls back to `solid`.
    Failed(RenderErrorKind),
}

/// Parameters captured by [`GlassSurface::prewarm`] for the offscreen validation frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrewarmRequest {
    /// Physical offscreen target dimensions `(width, height)`.
    pub size_px: (u32, u32),
    /// Logical-to-physical scale factor.
    pub scale: f32,
}

/// Lock-free per-surface runtime telemetry counters (`CORE-001` §"Standard API").
///
/// ```
/// use ouro_render::SurfaceStats;
///
/// let stats = SurfaceStats::new();
/// assert_eq!(stats.frames(), 0);
/// assert!(!stats.failed_look());
/// ```
#[derive(Debug, Default)]
pub struct SurfaceStats {
    last_gpu_ns: AtomicU64,
    last_encode_ns: AtomicU64,
    frames: AtomicU64,
    failed_look: AtomicBool,
}

impl SurfaceStats {
    /// Create zeroed [`SurfaceStats`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_gpu_ns: AtomicU64::new(0),
            last_encode_ns: AtomicU64::new(0),
            frames: AtomicU64::new(0),
            failed_look: AtomicBool::new(false),
        }
    }

    /// Last measured GPU pass duration in nanoseconds (`0` when unavailable).
    #[must_use]
    pub fn last_gpu_ns(&self) -> u64 {
        self.last_gpu_ns.load(Ordering::Relaxed)
    }

    /// Last measured CPU encode duration in nanoseconds.
    #[must_use]
    pub fn last_encode_ns(&self) -> u64 {
        self.last_encode_ns.load(Ordering::Relaxed)
    }

    /// Total number of rendered frames recorded for this surface.
    #[must_use]
    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }

    /// `true` if the surface's configured GPU look failed and fell back to `solid`.
    #[must_use]
    pub fn failed_look(&self) -> bool {
        self.failed_look.load(Ordering::Acquire)
    }

    /// Record timing for a completed frame.
    pub fn record_frame(&self, encode_ns: u64, gpu_ns: u64) {
        self.last_encode_ns.store(encode_ns, Ordering::Relaxed);
        if gpu_ns > 0 {
            self.last_gpu_ns.store(gpu_ns, Ordering::Relaxed);
        }
        self.frames.fetch_add(1, Ordering::Relaxed);
    }

    /// Record an asynchronous GPU timestamp readback duration in nanoseconds.
    pub fn record_gpu_ns(&self, gpu_ns: u64) {
        self.last_gpu_ns.store(gpu_ns, Ordering::Relaxed);
    }

    pub(crate) fn set_failed_look(&self, failed: bool) {
        self.failed_look.store(failed, Ordering::Release);
    }
}

/// Per-surface shared state connecting `ouro-ui`, `ouro-capture`, and the render pipeline.
///
/// ```
/// use ouro_render::looks::LookId;
/// use ouro_render::{Appearance, GlassScene, GlassSurface, PrewarmStatus};
/// use ouro_theme::SurfaceRole;
///
/// let surface = GlassSurface::new(
///     1,
///     Some(SurfaceRole::Bar),
///     LookId::LiquidGlass,
///     GlassScene::new(Appearance::default(), true, false),
/// );
/// assert_eq!(surface.effective_look(), LookId::Solid);
/// assert_eq!(surface.prewarm_status(), PrewarmStatus::Pending);
/// ```
pub struct GlassSurface {
    key: SurfaceKey,
    role: Option<SurfaceRole>,
    scene: Mutex<GlassScene>,
    backdrop: BackdropSlot,
    look: AtomicU8,
    prewarm: AtomicBool,
    prewarm_request: Mutex<Option<PrewarmRequest>>,
    prewarm_status: Mutex<PrewarmStatus>,
    safe_mode: AtomicBool,
    hidden: AtomicBool,
    base_tint: Mutex<Option<BaseTint>>,
    stats: SurfaceStats,
}

impl GlassSurface {
    /// Construct a new [`GlassSurface`] wrapped in a [`SurfaceHandle`].
    #[must_use]
    pub fn new(
        key: SurfaceKey,
        role: Option<SurfaceRole>,
        look: LookId,
        scene: GlassScene,
    ) -> SurfaceHandle {
        Arc::new(Self {
            key,
            role,
            scene: Mutex::new(scene),
            backdrop: BackdropSlot::new(),
            look: AtomicU8::new(look.to_u8()),
            prewarm: AtomicBool::new(false),
            prewarm_request: Mutex::new(None),
            prewarm_status: Mutex::new(PrewarmStatus::Pending),
            safe_mode: AtomicBool::new(false),
            hidden: AtomicBool::new(false),
            base_tint: Mutex::new(None),
            stats: SurfaceStats::new(),
        })
    }

    /// Process-unique surface key.
    #[must_use]
    pub const fn key(&self) -> SurfaceKey {
        self.key
    }

    /// Window-level [`SurfaceRole`], or `None` for regular xdg windows.
    #[must_use]
    pub const fn role(&self) -> Option<SurfaceRole> {
        self.role
    }

    /// Configured [`LookId`] before backdrop, pre-warm, failure, or safe-mode overrides.
    #[must_use]
    pub fn configured_look(&self) -> LookId {
        LookId::from_u8(self.look.load(Ordering::Acquire)).unwrap_or(LookId::Solid)
    }

    /// Lock the CPU-side [`GlassScene`] for mutation or reading.
    pub fn scene(&self) -> MutexGuard<'_, GlassScene> {
        match self.scene.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Poison-aware lock of the CPU-side [`GlassScene`] (`CORE-001` §"Failure", Slice 2 N6).
    ///
    /// Used by `OuroPipeline` so a poisoned scene mutex is treated as a look failure
    /// (falling back to `solid` with an error log) instead of silently reading corrupt state.
    pub fn try_scene(&self) -> Result<MutexGuard<'_, GlassScene>, RenderError> {
        match self.scene.lock() {
            Ok(guard) => Ok(guard),
            Err(_poisoned) => Err(RenderError::poisoned("glass_scene")),
        }
    }

    /// Update the configured [`LookId`] (e.g. on hot config reload).
    pub fn set_look(&self, look: LookId) {
        let prev = self.configured_look();
        self.look.store(look.to_u8(), Ordering::Release);
        if prev != look {
            self.stats.set_failed_look(false);
            gpu::clear_surface_suspect(self.key);
        }
    }

    /// Effective [`LookId`] for the current frame:
    /// - [`LookId::Solid`] while safe mode is active (per-surface or process-wide), configured
    ///   look is `solid`, the surface is marked suspect, or the configured GPU look failed;
    /// - the configured GPU look during an armed pre-warm frame (synthetic backdrop);
    /// - [`LookId::Solid`] while no real backdrop exists;
    /// - the configured GPU look once a real backdrop is present.
    #[must_use]
    pub fn effective_look(&self) -> LookId {
        if self.safe_mode.load(Ordering::Acquire) || gpu::is_safe_mode() {
            return LookId::Solid;
        }
        let configured = self.configured_look();
        if !configured.is_gpu() || self.stats.failed_look() || gpu::is_surface_suspect(self.key) {
            return LookId::Solid;
        }
        if self.prewarm.load(Ordering::Acquire) || self.backdrop.has_backdrop() {
            configured
        } else {
            LookId::Solid
        }
    }

    /// Arm an offscreen pre-warm frame at `size_px` and `scale` (`CORE-001` N2/S11).
    ///
    /// Returns `Err(RenderError)` with [`RenderErrorKind::InvalidArgument`] when `size_px`
    /// has a zero dimension, `scale` is not finite or `<= 0.0`, or the configured look is
    /// [`LookId::Solid`].
    pub fn prewarm(&self, size_px: (u32, u32), scale: f32) -> Result<(), RenderError> {
        if size_px.0 == 0 || size_px.1 == 0 {
            return Err(RenderError::invalid_argument(
                "prewarm size_px must have non-zero width and height",
            ));
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(RenderError::invalid_argument(
                "prewarm scale must be finite and positive",
            ));
        }
        if !self.configured_look().is_gpu() {
            return Err(RenderError::invalid_argument(
                "prewarm requires a GPU look (configured look is solid)",
            ));
        }

        match self.prewarm_request.lock() {
            Ok(mut guard) => *guard = Some(PrewarmRequest { size_px, scale }),
            Err(mut poisoned) => **poisoned.get_mut() = Some(PrewarmRequest { size_px, scale }),
        }
        match self.prewarm_status.lock() {
            Ok(mut guard) => *guard = PrewarmStatus::Pending,
            Err(mut poisoned) => **poisoned.get_mut() = PrewarmStatus::Pending,
        }
        self.stats.set_failed_look(false);
        gpu::clear_surface_suspect(self.key);
        self.prewarm.store(true, Ordering::Release);
        Ok(())
    }

    /// Current outcome of [`Self::prewarm`].
    #[must_use]
    pub fn prewarm_status(&self) -> PrewarmStatus {
        match self.prewarm_status.lock() {
            Ok(guard) => *guard,
            Err(poisoned) => *poisoned.into_inner(),
        }
    }

    /// Pending [`PrewarmRequest`] if a pre-warm frame is currently armed.
    #[must_use]
    pub fn prewarm_request(&self) -> Option<PrewarmRequest> {
        if !self.prewarm.load(Ordering::Acquire) {
            return None;
        }
        match self.prewarm_request.lock() {
            Ok(guard) => *guard,
            Err(poisoned) => *poisoned.into_inner(),
        }
    }

    /// Record the outcome of the pre-warm validation frame, disarming the pre-warm flag.
    ///
    /// On `Ok(())`, [`Self::prewarm_status`] becomes [`PrewarmStatus::Ready`] while
    /// [`Self::effective_look`] returns to [`LookId::Solid`] until a real backdrop arrives.
    /// On `Err(kind)`, [`Self::prewarm_status`] becomes [`PrewarmStatus::Failed`] and
    /// the GPU look is marked failed.
    pub fn complete_prewarm(&self, outcome: Result<(), RenderErrorKind>) {
        self.prewarm.store(false, Ordering::Release);
        let status = match outcome {
            Ok(()) => PrewarmStatus::Ready,
            Err(kind) => {
                self.stats.set_failed_look(true);
                PrewarmStatus::Failed(kind)
            }
        };
        match self.prewarm_status.lock() {
            Ok(mut guard) => *guard = status,
            Err(mut poisoned) => **poisoned.get_mut() = status,
        }
    }

    /// Mark the configured GPU look as failed for this surface, forcing `solid`.
    pub fn mark_look_failed(&self) {
        self.stats.set_failed_look(true);
    }

    /// Clear a prior GPU look failure flag and suspect marker.
    pub fn clear_look_failed(&self) {
        self.stats.set_failed_look(false);
        gpu::clear_surface_suspect(self.key);
    }

    /// Enable or disable safe mode for this surface (when `true`, `effective_look` is `solid`).
    pub fn set_safe_mode(&self, active: bool) {
        self.safe_mode.store(active, Ordering::Release);
    }

    /// `true` when safe mode is active for this surface (or process-wide).
    #[must_use]
    pub fn is_safe_mode(&self) -> bool {
        self.safe_mode.load(Ordering::Acquire) || gpu::is_safe_mode()
    }

    /// Access the surface's [`BackdropSlot`] (producer: `ouro-capture`; consumer: pipeline).
    #[must_use]
    pub const fn backdrop(&self) -> &BackdropSlot {
        &self.backdrop
    }

    /// Set or clear the optional panel background [`BaseTint`].
    pub fn set_base_tint(&self, tint: Option<BaseTint>) {
        match self.base_tint.lock() {
            Ok(mut guard) => *guard = tint,
            Err(mut poisoned) => **poisoned.get_mut() = tint,
        }
    }

    /// Current panel background [`BaseTint`], if set.
    #[must_use]
    pub fn base_tint(&self) -> Option<BaseTint> {
        match self.base_tint.lock() {
            Ok(guard) => *guard,
            Err(poisoned) => *poisoned.into_inner(),
        }
    }

    /// Mark whether this surface is currently hidden (`render.keep_hidden_state`).
    pub fn set_hidden(&self, hidden: bool) {
        self.hidden.store(hidden, Ordering::Release);
    }

    /// `true` when this surface is currently marked hidden.
    #[must_use]
    pub fn is_hidden(&self) -> bool {
        self.hidden.load(Ordering::Acquire)
    }

    /// Read-only access to the surface's lock-free [`SurfaceStats`].
    #[must_use]
    pub const fn stats(&self) -> &SurfaceStats {
        &self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prewarm_retry_after_failure_clears_failed_look_and_restores_effective_look() {
        let surface = GlassSurface::new(1, None, LookId::LiquidGlass, GlassScene::default());
        assert!(surface.prewarm((64, 64), 1.0).is_ok());
        assert_eq!(surface.effective_look(), LookId::LiquidGlass);

        surface.complete_prewarm(Err(RenderErrorKind::GpuValidation));
        assert_eq!(
            surface.prewarm_status(),
            PrewarmStatus::Failed(RenderErrorKind::GpuValidation)
        );
        assert!(surface.stats().failed_look());
        assert_eq!(surface.effective_look(), LookId::Solid);

        // Retry prewarm: failed_look must clear so effective_look reflects the retried prewarm.
        assert!(surface.prewarm((64, 64), 1.0).is_ok());
        assert_eq!(surface.prewarm_status(), PrewarmStatus::Pending);
        assert!(!surface.stats().failed_look());
        assert_eq!(surface.effective_look(), LookId::LiquidGlass);

        surface.complete_prewarm(Ok(()));
        assert_eq!(surface.prewarm_status(), PrewarmStatus::Ready);
        assert!(!surface.stats().failed_look());
        assert_eq!(surface.effective_look(), LookId::Solid);
    }
}
