//! Fixed-capacity suspect ledger, OOM/pre-warm retry state machines, startup safe mode,
//! and device-request retry helpers (`CORE-001` Slice 4, re-exported under [`crate::gpu`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use ouro_runtime::FaultError;
use ouro_runtime::gpu_faults::FaultStatus;
use tracing::{error, info};

use crate::error::{GpuError, RenderError};
use crate::looks::block_on_reactor_free;
use crate::surface::{GlassSurface, SurfaceHandle, SurfaceKey};

/// Fixed capacity of the per-frame prepared/suspect surface ledger (`CORE-001` §"Standard API").
pub const FRAME_LEDGER_CAPACITY: usize = 16;

/// Process-wide safe-mode override set at startup when `ouro_runtime::gpu_faults::status()`
/// reports safe mode (`render.look = solid` until next login).
static SAFE_MODE: AtomicBool = AtomicBool::new(false);

/// Global fixed-capacity frame ledger connecting `OuroPipeline::prepare`, `FrameCheck`,
/// `mark_frame_suspect()`, and `GlassSurface::effective_look()`.
static GLOBAL_LEDGER: Mutex<GlobalFrameLedger> = Mutex::new(GlobalFrameLedger::new());

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PreparedKeyEntry {
    key: SurfaceKey,
    uploaded_capture: bool,
}

/// Fixed-capacity (`16`-entry, zero-allocation) ledger tracking surfaces prepared in the
/// current frame and surfaces marked suspect after a failed frame (`CORE-001` §"Standard API").
///
/// ```
/// use ouro_render::gpu::SuspectLedger;
///
/// let mut ledger = SuspectLedger::new();
/// ledger.record_prepared(42, true);
/// ledger.mark_all_suspect();
/// assert!(ledger.is_suspect(42));
/// assert!(ledger.take_upload_invalidated(42));
/// assert!(!ledger.take_upload_invalidated(42));
/// ```
#[derive(Clone, Debug)]
pub struct SuspectLedger {
    prepared: [Option<PreparedKeyEntry>; FRAME_LEDGER_CAPACITY],
    prepared_len: usize,
    suspect: [Option<SurfaceKey>; FRAME_LEDGER_CAPACITY],
    upload_invalidated: [Option<SurfaceKey>; FRAME_LEDGER_CAPACITY],
}

impl Default for SuspectLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl SuspectLedger {
    /// Create an empty fixed-capacity [`SuspectLedger`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            prepared: [None; FRAME_LEDGER_CAPACITY],
            prepared_len: 0,
            suspect: [None; FRAME_LEDGER_CAPACITY],
            upload_invalidated: [None; FRAME_LEDGER_CAPACITY],
        }
    }

    /// `true` when no prepared entries and no suspect entries are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.prepared_len == 0 && self.suspect.iter().all(Option::is_none)
    }

    /// Number of distinct surfaces recorded as prepared in the current frame.
    #[must_use]
    pub const fn prepared_len(&self) -> usize {
        self.prepared_len
    }

    /// Record a surface prepared with a GPU look in the current frame (deduplicated; bounded
    /// at [`FRAME_LEDGER_CAPACITY`] with zero allocations).
    pub fn record_prepared(&mut self, key: SurfaceKey, uploaded_capture: bool) {
        for slot in &mut self.prepared {
            if let Some(entry) = slot
                && entry.key == key
            {
                entry.uploaded_capture |= uploaded_capture;
                return;
            }
        }
        for slot in &mut self.prepared {
            if slot.is_none() {
                *slot = Some(PreparedKeyEntry {
                    key,
                    uploaded_capture,
                });
                self.prepared_len = self.prepared_len.saturating_add(1);
                return;
            }
        }
    }

    /// Mark every surface prepared in the current frame as suspect, and flag any surface that
    /// uploaded a capture in this frame for `R75-3` backdrop invalidation.
    pub fn mark_all_suspect(&mut self) {
        for entry in self.prepared.iter().flatten() {
            Self::insert_unique(&mut self.suspect, entry.key);
            if entry.uploaded_capture {
                Self::insert_unique(&mut self.upload_invalidated, entry.key);
            }
        }
    }

    /// `true` if `key` is currently marked suspect.
    #[must_use]
    pub fn is_suspect(&self, key: SurfaceKey) -> bool {
        self.suspect.contains(&Some(key))
    }

    /// Clear the suspect flag for `key`.
    pub fn clear_suspect(&mut self, key: SurfaceKey) {
        for slot in &mut self.suspect {
            if *slot == Some(key) {
                *slot = None;
            }
        }
    }

    /// Clear all prepared entries at the end of a frame (`Pipeline::trim`).
    pub fn clear_prepared(&mut self) {
        self.prepared = [None; FRAME_LEDGER_CAPACITY];
        self.prepared_len = 0;
    }

    /// Consume the `R75-3` upload-invalidation flag for `key`, returning `true` once if the
    /// surface's raw and normalised backdrop textures must be discarded.
    pub fn take_upload_invalidated(&mut self, key: SurfaceKey) -> bool {
        for slot in &mut self.upload_invalidated {
            if *slot == Some(key) {
                *slot = None;
                return true;
            }
        }
        false
    }

    fn insert_unique(slots: &mut [Option<SurfaceKey>; FRAME_LEDGER_CAPACITY], key: SurfaceKey) {
        if slots.contains(&Some(key)) {
            return;
        }
        for slot in slots.iter_mut() {
            if slot.is_none() {
                *slot = Some(key);
                return;
            }
        }
    }
}

struct GlobalFrameLedger {
    ledger: SuspectLedger,
    handles: [Option<(SurfaceKey, Weak<GlassSurface>, bool)>; FRAME_LEDGER_CAPACITY],
}

impl GlobalFrameLedger {
    const fn new() -> Self {
        Self {
            ledger: SuspectLedger::new(),
            handles: [const { None }; FRAME_LEDGER_CAPACITY],
        }
    }

    fn record_prepared(&mut self, surface: &SurfaceHandle, uploaded_capture: bool) {
        let key = surface.key();
        self.ledger.record_prepared(key, uploaded_capture);
        for slot in &mut self.handles {
            if let Some((k, weak, uploaded)) = slot
                && *k == key
            {
                *weak = Arc::downgrade(surface);
                *uploaded |= uploaded_capture;
                return;
            }
        }
        for slot in &mut self.handles {
            if slot.is_none() {
                *slot = Some((key, Arc::downgrade(surface), uploaded_capture));
                return;
            }
        }
    }

    fn clear_prepared(&mut self) {
        self.ledger.clear_prepared();
        for slot in &mut self.handles {
            *slot = None;
        }
    }
}

pub(crate) fn record_frame_prepared(surface: &SurfaceHandle, uploaded_capture: bool) {
    if let Ok(mut guard) = GLOBAL_LEDGER.lock() {
        guard.record_prepared(surface, uploaded_capture);
    }
}

pub(crate) fn clear_frame_prepared() {
    if let Ok(mut guard) = GLOBAL_LEDGER.lock() {
        guard.clear_prepared();
    }
}

/// Mark every GPU look prepared since the last `trim` as suspect (`CORE-001` §"Standard API").
///
/// Surfaces that uploaded a capture in the failing frame also have their
/// [`crate::BackdropSlot`] marked unusable immediately (`R75-3`) so they render `solid` until
/// the next delivered capture.
pub fn mark_frame_suspect() {
    let mut to_invalidate: [Option<SurfaceHandle>; FRAME_LEDGER_CAPACITY] = [const { None }; 16];
    let mut count = 0usize;
    if let Ok(mut guard) = GLOBAL_LEDGER.lock() {
        guard.ledger.mark_all_suspect();
        for entry in guard.handles.iter().flatten() {
            if entry.2
                && let Some(surface) = entry.1.upgrade()
                && let Some(dst) = to_invalidate.get_mut(count)
            {
                *dst = Some(surface);
                count = count.saturating_add(1);
            }
        }
    }
    for surface in to_invalidate.iter().flatten() {
        surface.backdrop().mark_unusable();
    }
}

/// `true` if `key` is currently marked suspect by [`mark_frame_suspect`].
#[must_use]
pub fn is_surface_suspect(key: SurfaceKey) -> bool {
    GLOBAL_LEDGER
        .lock()
        .is_ok_and(|guard| guard.ledger.is_suspect(key))
}

/// Clear the suspect flag for `key` (e.g. after switching looks or retrying after cooldown).
pub fn clear_surface_suspect(key: SurfaceKey) {
    if let Ok(mut guard) = GLOBAL_LEDGER.lock() {
        guard.ledger.clear_suspect(key);
    }
}

pub(crate) fn take_surface_upload_invalidated(key: SurfaceKey) -> bool {
    GLOBAL_LEDGER
        .lock()
        .is_ok_and(|mut guard| guard.ledger.take_upload_invalidated(key))
}

/// Per-surface GPU out-of-memory retry state machine (`render.retry.look_oom`,
/// `render.release_unused_after_s`; `CORE-001` §"Failure").
#[derive(Clone, Copy, Debug)]
pub struct OomRetryState {
    retries_used: u8,
    max_retries: u8,
    cooldown: Duration,
    cooldown_until: Option<Instant>,
    session_failed: bool,
}

impl OomRetryState {
    /// Construct an [`OomRetryState`] with `max_retries` (`render.retry.look_oom`) and
    /// `cooldown` (`render.release_unused_after_s`).
    #[must_use]
    pub const fn new(max_retries: u8, cooldown: Duration) -> Self {
        Self {
            retries_used: 0,
            max_retries,
            cooldown,
            cooldown_until: None,
            session_failed: false,
        }
    }

    /// Number of OOM retries consumed so far.
    #[must_use]
    pub const fn retries_used(&self) -> u8 {
        self.retries_used
    }

    /// `true` once the retry budget has been exhausted and the look is failed for the session.
    #[must_use]
    pub const fn is_session_failed(&self) -> bool {
        self.session_failed
    }

    /// `true` while waiting for the post-OOM cooldown before retrying glass.
    #[must_use]
    pub fn is_cooling_down(&self, now: Instant) -> bool {
        self.cooldown_until.is_some_and(|until| now < until)
    }

    /// Record a GPU `OutOfMemory` error at `now`.
    ///
    /// Returns `true` if the retry budget is now exhausted (`session_failed == true`), or
    /// `false` if a cooldown retry was scheduled.
    pub fn record_oom(&mut self, now: Instant) -> bool {
        if self.retries_used >= self.max_retries {
            self.session_failed = true;
            self.cooldown_until = None;
            return true;
        }
        self.retries_used = self.retries_used.saturating_add(1);
        self.cooldown_until = if self.cooldown.is_zero() {
            None
        } else {
            Some(now + self.cooldown)
        };
        false
    }
}

/// Per-surface pre-warm retry budget tracker (`render.retry.prewarm`; `CORE-001` §"Failure").
#[derive(Clone, Copy, Debug)]
pub struct PrewarmRetryState {
    retries_used: u8,
    max_retries: u8,
}

impl PrewarmRetryState {
    /// Construct a [`PrewarmRetryState`] with `max_retries` (`render.retry.prewarm`).
    #[must_use]
    pub const fn new(max_retries: u8) -> Self {
        Self {
            retries_used: 0,
            max_retries,
        }
    }

    /// `true` when at least one pre-warm retry remains.
    #[must_use]
    pub const fn can_retry(&self) -> bool {
        self.retries_used < self.max_retries
    }

    /// `true` when no pre-warm retries remain.
    #[must_use]
    pub const fn is_exhausted(&self) -> bool {
        !self.can_retry()
    }

    /// Consume one pre-warm retry, returning `true` if allowed or `false` if exhausted.
    pub const fn consume_retry(&mut self) -> bool {
        if self.retries_used < self.max_retries {
            self.retries_used += 1;
            true
        } else {
            false
        }
    }
}

/// Evaluate startup safe mode from a pre-fetched [`FaultStatus`] result (`CORE-001` §"Device,
/// adapter and errors").
#[must_use]
pub fn startup_safe_mode_from_status(faults: Result<FaultStatus, FaultError>) -> bool {
    match faults {
        Ok(status) if status.safe_mode => {
            info!(
                gpu_faults = status.recent,
                look = "solid",
                reason = "gpu-fault safe mode",
                "GPU-fault safe mode active; overriding render.look to solid until next login"
            );
            true
        }
        _ => false,
    }
}

/// Read [`ouro_runtime::gpu_faults::status`] at startup and latch the process-wide safe-mode
/// override (`render.look = solid` until next login) when active.
#[must_use]
pub fn check_startup_safe_mode() -> bool {
    let active = startup_safe_mode_from_status(ouro_runtime::gpu_faults::status());
    SAFE_MODE.store(active, Ordering::Release);
    active
}

/// `true` when the process-wide startup safe-mode override is active.
#[must_use]
pub fn is_safe_mode() -> bool {
    SAFE_MODE.load(Ordering::Acquire)
}

/// Explicitly set or clear the process-wide safe-mode override.
pub fn set_safe_mode_override(active: bool) {
    SAFE_MODE.store(active, Ordering::Release);
}

/// Pure retry helper for `RequestDeviceFailed` (`render.retry.device_request`; `CORE-001`
/// §"Failure").
///
/// The first attempt passes `use_optional_features = true`; up to `max_retries` subsequent
/// attempts pass `use_optional_features = false`.
pub fn retry_device_request<D, E, F>(max_retries: u8, mut attempt: F) -> Result<D, E>
where
    F: FnMut(bool) -> Result<D, E>,
{
    match attempt(true) {
        Ok(device) => Ok(device),
        Err(mut last_err) => {
            for _ in 0..max_retries {
                match attempt(false) {
                    Ok(device) => return Ok(device),
                    Err(err) => last_err = err,
                }
            }
            Err(last_err)
        }
    }
}

/// Request a [`wgpu::Device`] from `adapter`, retrying up to `max_retries`
/// (`render.retry.device_request`) without `optional_features` on failure.
pub fn request_device_with_retries(
    adapter: &wgpu::Adapter,
    required_features: wgpu::Features,
    optional_features: wgpu::Features,
    max_retries: u8,
) -> Result<(wgpu::Device, wgpu::Queue), RenderError> {
    let available = adapter.features();
    retry_device_request(max_retries, |with_optional| {
        let features = if with_optional {
            required_features | (optional_features & available)
        } else {
            required_features
        };
        block_on_reactor_free(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ouro-render device"),
            required_features: features,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .map_err(|err| {
            RenderError::from(GpuError::internal(format!("request_device failed: {err}")))
        })
    })
}

/// Log a `NoAdapterFound` error and terminate with [`ouro_runtime::exit_config_error`] (exit 78).
pub fn exit_on_no_adapter(detail: &str) -> ! {
    error!(
        reason = "no vulkan adapter",
        error = detail,
        exit_code = 78_u8,
        "no usable Vulkan adapter found"
    );
    ouro_runtime::exit_config_error("no vulkan adapter")
}

/// Log an exhausted `RequestDeviceFailed` error and terminate with
/// [`ouro_runtime::exit_config_error`] (exit 78).
pub fn exit_on_device_request_failed(detail: &str) -> ! {
    error!(
        reason = "no vulkan device",
        error = detail,
        exit_code = 78_u8,
        "Vulkan device request failed after retries"
    );
    ouro_runtime::exit_config_error("no vulkan device")
}
