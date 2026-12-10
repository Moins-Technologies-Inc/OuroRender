//! GPU error policy, off-frame error scopes, zero-allocation per-frame `FrameCheck`,
//! device-lost tracking, and recovery re-exports (`CORE-001` §"Standard API", §"Device,
//! adapter and errors"; `INTERFACES.md` R-P1).

use core::cell::{Cell, RefCell};
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use std::collections::hash_map::DefaultHasher;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use tracing::{debug, error};

use crate::error::{GpuError, RenderError};
use crate::looks::block_on_reactor_free;

pub use crate::recovery::{
    FRAME_LEDGER_CAPACITY, OomRetryState, PrewarmRetryState, SuspectLedger,
    check_startup_safe_mode, clear_surface_suspect, exit_on_device_request_failed,
    exit_on_no_adapter, is_safe_mode, is_surface_suspect, mark_frame_suspect,
    request_device_with_retries, retry_device_request, set_safe_mode_override,
    startup_safe_mode_from_status,
};
pub(crate) use crate::recovery::{
    clear_frame_prepared, record_frame_prepared, take_surface_upload_invalidated,
};

/// Process-wide device-lost flag set by the `set_device_lost_callback` handler.
static GPU_LOST: AtomicBool = AtomicBool::new(false);

/// Set of hashed `wgpu::Device` identities that already have handlers installed (no strong
/// `Device` references are retained).
static INSTALLED_DEVICES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

type FaultCallback = Arc<dyn Fn(&'static str, &str) + Send + Sync>;

/// Process-wide policy invoked when an uncaptured GPU error occurs outside an armed
/// [`FrameCheck`] window (`CORE-001` §"Device, adapter and errors").
#[derive(Clone)]
pub struct ErrorPolicy {
    handler: Option<FaultCallback>,
}

impl fmt::Debug for ErrorPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ErrorPolicy")
            .field("custom_handler", &self.handler.is_some())
            .finish()
    }
}

impl Default for ErrorPolicy {
    fn default() -> Self {
        Self::production()
    }
}

impl ErrorPolicy {
    /// Production policy: records the GPU fault via [`ouro_runtime::gpu_faults::record`] and
    /// terminates with [`ouro_runtime::exit_for_restart`] (exit code 75).
    ///
    /// ```
    /// use ouro_render::gpu::ErrorPolicy;
    ///
    /// let policy = ErrorPolicy::production();
    /// let _ = format!("{policy:?}");
    /// ```
    #[must_use]
    pub const fn production() -> Self {
        Self { handler: None }
    }

    /// Custom fault callback used in tests to observe uncaptured GPU faults without
    /// terminating the test runner process.
    #[must_use]
    pub fn with_fault_handler(handler: FaultCallback) -> Self {
        Self {
            handler: Some(handler),
        }
    }

    fn handle_fault(&self, reason: &'static str, detail: &str) {
        if let Some(cb) = &self.handler {
            cb(reason, detail);
        } else {
            drop(ouro_runtime::gpu_faults::record(reason));
            ouro_runtime::exit_for_restart(reason);
        }
    }
}

fn device_identity(device: &wgpu::Device) -> u64 {
    let mut hasher = DefaultHasher::new();
    device.hash(&mut hasher);
    hasher.finish()
}

fn gpu_error_from_wgpu(err: wgpu::Error) -> GpuError {
    match err {
        wgpu::Error::Validation { description, .. } => GpuError::validation(description),
        wgpu::Error::OutOfMemory { source } => GpuError::out_of_memory(source.to_string()),
        wgpu::Error::Internal { description, .. } => GpuError::internal(description),
    }
}

struct InstalledDeviceGuard {
    id: u64,
}

impl Drop for InstalledDeviceGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = INSTALLED_DEVICES.lock()
            && let Some(pos) = guard.iter().position(|&x| x == self.id)
        {
            guard.swap_remove(pos);
        }
    }
}

/// Install `ouro-render`'s device-lost callback and uncaptured-error handler once per
/// [`wgpu::Device`] (`CORE-001` §"Standard API", R-P1).
///
/// Replaces `wgpu`'s panicking default handler:
/// - Errors on a thread with an armed [`FrameCheck`] are captured in the thread-local slot
///   with zero allocations on clean frames.
/// - All other uncaptured errors log adapter metadata and invoke `policy` (in production:
///   `gpu_faults::record` + `exit_for_restart`, exit 75).
/// - Device loss logs adapter metadata and sets [`lost`] (`GPU_LOST = true`).
///
/// Returns `Err(RenderError)` with [`crate::error::RenderErrorKind::InvalidArgument`] if
/// handlers were already installed for `device`.
pub fn install_handlers(
    device: &wgpu::Device,
    info: &wgpu::AdapterInfo,
    policy: &ErrorPolicy,
) -> Result<(), RenderError> {
    let id = device_identity(device);
    {
        let Ok(mut guard) = INSTALLED_DEVICES.lock() else {
            return Err(RenderError::poisoned("gpu_installed_devices"));
        };
        if guard.contains(&id) {
            return Err(RenderError::invalid_argument(
                "GPU error handlers already installed for this device",
            ));
        }
        guard.push(id);
    }

    let lost_info = info.clone();
    device.set_device_lost_callback(move |reason, message| {
        GPU_LOST.store(true, Ordering::Release);
        error!(
            adapter.name = %lost_info.name,
            adapter.vendor = lost_info.vendor,
            adapter.device_type = ?lost_info.device_type,
            adapter.backend = ?lost_info.backend,
            adapter.driver = %lost_info.driver,
            reason = ?reason,
            error = %message,
            error.class = "device-lost",
            exit_code = 75_u8,
            "GPU device lost"
        );
    });

    let err_info = info.clone();
    let err_policy = policy.clone();
    let device_guard = InstalledDeviceGuard { id };
    device.on_uncaptured_error(Arc::new(move |wgpu_err: wgpu::Error| {
        let _keep_registered = &device_guard;
        let gpu_err = gpu_error_from_wgpu(wgpu_err);
        if let Err(uncaptured) = deliver_frame_error(gpu_err) {
            error!(
                adapter.name = %err_info.name,
                adapter.vendor = err_info.vendor,
                adapter.device_type = ?err_info.device_type,
                adapter.backend = ?err_info.backend,
                adapter.driver = %err_info.driver,
                reason = "gpu uncaptured error",
                error = %uncaptured,
                error.class = "uncaptured",
                exit_code = 75_u8,
                "uncaptured GPU error outside FrameCheck window"
            );
            err_policy.handle_fault("gpu uncaptured error", uncaptured.message());
        }
    }));

    Ok(())
}

/// Run `f` inside `Validation`, `OutOfMemory`, and `Internal` `wgpu` error scopes on the
/// calling thread, popping them immediately via [`block_on_reactor_free`] (`CORE-001` S1).
///
/// Use only off the live frame path (resource creation, off-frame uploads, look-validation
/// frames) because each `pop_error_scope` boxes a ready future in `wgpu-core`.
pub fn scoped<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> Result<T, GpuError> {
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);

    let value = f();

    let err_internal = block_on_reactor_free(internal.pop());
    let err_oom = block_on_reactor_free(oom.pop());
    let err_validation = block_on_reactor_free(validation.pop());

    if let Some(err) = err_oom.or(err_validation).or(err_internal) {
        return Err(gpu_error_from_wgpu(err));
    }
    Ok(value)
}

thread_local! {
    static FRAME_CHECK_ARMED: Cell<bool> = const { Cell::new(false) };
    static FRAME_CHECK_ERROR: RefCell<Option<GpuError>> = const { RefCell::new(None) };
}

/// Returns `true` when a [`FrameCheck`] window is currently armed on the calling thread.
///
/// Used by `OuroPipeline::prepare` (`R3-1`): when armed, per-capture `write_texture` and
/// texture allocations run directly inside the window with zero error-scope allocations.
#[must_use]
pub fn is_frame_check_armed() -> bool {
    FRAME_CHECK_ARMED.with(Cell::get)
}

/// Deliver a [`GpuError`] to the calling thread's armed [`FrameCheck`] window, if any.
///
/// Returns `Ok(())` if the error was captured by an armed [`FrameCheck`] on this thread
/// (retaining the first error of the window), or `Err(err)` if no window is armed on this
/// thread.
pub fn deliver_frame_error(err: GpuError) -> Result<(), GpuError> {
    if !is_frame_check_armed() {
        return Err(err);
    }
    FRAME_CHECK_ERROR.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.is_none() {
            *guard = Some(err);
        } else {
            debug!(
                error = %err,
                "additional GPU error inside armed FrameCheck ignored; keeping first error"
            );
        }
    });
    Ok(())
}

/// Zero-allocation thread-local per-frame GPU error capture guard (`!Send`, `!Sync`;
/// `CORE-001` S1/S2).
///
/// Armed before `Renderer::draw` via [`arm_frame_check`] and disarmed by [`Self::finish`] or
/// [`Drop`].
#[must_use = "call finish(encoder) or drop explicitly to disarm FrameCheck"]
pub struct FrameCheck {
    active: bool,
    _not_send_or_sync: PhantomData<*mut ()>,
}

/// Arm the thread-local [`FrameCheck`] window on the calling thread with zero allocations.
///
/// ```
/// use ouro_render::gpu::{arm_frame_check, is_frame_check_armed};
///
/// assert!(!is_frame_check_armed());
/// let check = arm_frame_check();
/// assert!(is_frame_check_armed());
/// drop(check);
/// assert!(!is_frame_check_armed());
/// ```
pub fn arm_frame_check() -> FrameCheck {
    FRAME_CHECK_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
    FRAME_CHECK_ARMED.with(|armed| armed.set(true));
    FrameCheck {
        active: true,
        _not_send_or_sync: PhantomData,
    }
}

impl FrameCheck {
    /// Finish `encoder` while the capture window is armed, then disarm.
    ///
    /// Returns `Ok(command_buffer)` on a clean frame (zero extra allocations beyond
    /// `encoder.finish()`), or `Err(first_error)` if any immediate or encoding error reached
    /// the uncaptured handler on this thread during the frame.
    pub fn finish(
        mut self,
        encoder: wgpu::CommandEncoder,
    ) -> Result<wgpu::CommandBuffer, GpuError> {
        let command_buffer = encoder.finish();
        match self.take_error_inner() {
            Some(err) => {
                drop(command_buffer);
                Err(err)
            }
            None => Ok(command_buffer),
        }
    }

    /// Disarm the window and return the first captured [`GpuError`], if any.
    #[must_use]
    pub fn take_error_and_disarm(mut self) -> Option<GpuError> {
        self.take_error_inner()
    }

    fn take_error_inner(&mut self) -> Option<GpuError> {
        if !self.active {
            return None;
        }
        self.active = false;
        FRAME_CHECK_ARMED.with(|armed| armed.set(false));
        FRAME_CHECK_ERROR.with(|slot| slot.borrow_mut().take())
    }
}

impl Drop for FrameCheck {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            FRAME_CHECK_ARMED.with(|armed| armed.set(false));
            FRAME_CHECK_ERROR.with(|slot| {
                *slot.borrow_mut() = None;
            });
        }
    }
}

/// `GPU_LOST` flag set by the device-lost callback (`CORE-001` §"Standard API").
#[must_use]
pub fn lost() -> bool {
    GPU_LOST.load(Ordering::Acquire)
}

/// Reset the process-wide `GPU_LOST` flag (test/fault-injection helper only).
#[cfg(any(test, feature = "fault-injection"))]
pub fn reset_lost_for_test() {
    GPU_LOST.store(false, Ordering::Release);
}
