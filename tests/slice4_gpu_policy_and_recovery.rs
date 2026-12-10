//! Hermetic CPU unit/integration tests for `CORE-001` Slice 4:
//! - `ouro_render::gpu::{arm_frame_check, deliver_frame_error, is_frame_check_armed}`
//! - Fixed-capacity 16-entry `SuspectLedger`
//! - `OomRetryState` (`render.retry.look_oom`) & `PrewarmRetryState` (`render.retry.prewarm`)
//! - R75-3 failed-upload backdrop invalidation state machine
//! - Startup safe mode override & `retry_device_request`
//! - `fault-injection` feature: `DevFault` / `render.dev.fault` config parsing

#![cfg(feature = "gpu")]

use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use ouro_capture::{
    Captured, DamageRects, LogicalRect, PhysicalRect, PixelFormat, SurfacePool, Transform,
};
use ouro_render::error::GpuError;
use ouro_render::gpu::{
    FRAME_LEDGER_CAPACITY, OomRetryState, PrewarmRetryState, SuspectLedger, arm_frame_check,
    deliver_frame_error, is_frame_check_armed, retry_device_request, startup_safe_mode_from_status,
};
use ouro_render::looks::LookId;
use ouro_render::{Appearance, GlassScene, GlassSurface};
use ouro_runtime::gpu_faults::FaultStatus;
use ouro_theme::SurfaceRole;

fn make_capture(pool: &SurfacePool) -> Captured {
    let writer = pool.try_acquire_write(64, 16);
    assert!(writer.is_ok(), "pool acquire failed");
    let Ok(writer) = writer else {
        unreachable!();
    };
    Captured {
        lease: writer.into_lease(),
        size: (4, 4),
        format: PixelFormat::Bgra8,
        transform: Transform::IDENTITY,
        src: PhysicalRect {
            x: 0,
            y: 0,
            w: 4,
            h: 4,
        },
        damage: DamageRects::full((4, 4)),
        scale: 1.0,
        logical: LogicalRect {
            x: 0,
            y: 0,
            w: 4,
            h: 4,
        },
    }
}

#[test]
fn frame_check_captures_same_thread_and_isolates_other_threads() {
    assert!(!is_frame_check_armed());
    let check = arm_frame_check();
    assert!(is_frame_check_armed());

    // An error on a different thread must NOT be captured by this thread's FrameCheck.
    let (tx, rx) = mpsc::channel();
    let other = thread::spawn(move || {
        assert!(!is_frame_check_armed());
        let res = deliver_frame_error(GpuError::validation("other-thread error"));
        assert!(tx.send(res.is_err()).is_ok());
    });
    assert!(other.join().is_ok());
    assert_eq!(
        rx.recv().ok(),
        Some(true),
        "other thread error must not be captured"
    );

    // An error on the same thread MUST be captured, and subsequent errors keep the first.
    assert!(deliver_frame_error(GpuError::validation("first-error")).is_ok());
    assert!(deliver_frame_error(GpuError::internal("second-error")).is_ok());

    let captured = check.take_error_and_disarm();
    assert!(!is_frame_check_armed());
    assert!(
        captured.is_some(),
        "expected captured error from same thread"
    );
    if let Some(err) = captured {
        assert_eq!(err.message(), "first-error");
    }
}

#[test]
fn frame_check_disarms_on_drop() {
    assert!(!is_frame_check_armed());
    {
        let _check = arm_frame_check();
        assert!(is_frame_check_armed());
    }
    assert!(!is_frame_check_armed());
    // After drop, an error on this thread is NOT captured.
    let res = deliver_frame_error(GpuError::validation("after-drop"));
    assert!(res.is_err());
}

#[test]
fn suspect_ledger_fixed_capacity_16_dedups_and_marks_suspect() {
    let mut ledger = SuspectLedger::new();
    assert_eq!(FRAME_LEDGER_CAPACITY, 16);
    assert!(ledger.is_empty());

    // Record 20 keys (with duplicates); ledger stays bounded at 16 without panicking.
    for key in 1..=20_u64 {
        ledger.record_prepared(key, false);
        ledger.record_prepared(key, false);
    }
    assert_eq!(ledger.prepared_len(), FRAME_LEDGER_CAPACITY);

    ledger.mark_all_suspect();
    assert!(ledger.is_suspect(1));
    assert!(ledger.is_suspect(16));
    assert!(!ledger.is_suspect(17));

    ledger.clear_prepared();
    assert_eq!(ledger.prepared_len(), 0);
    // Suspect flags remain until explicitly cleared.
    assert!(ledger.is_suspect(1));

    ledger.clear_suspect(1);
    assert!(!ledger.is_suspect(1));
}

#[test]
fn oom_retry_state_transitions_and_exhaustion() {
    let mut state = OomRetryState::new(2, Duration::from_secs(30));
    let t0 = Instant::now();

    assert!(!state.is_cooling_down(t0));
    assert!(!state.is_session_failed());

    // 1st OOM -> enters cooldown, not session failed.
    assert!(!state.record_oom(t0));
    assert_eq!(state.retries_used(), 1);
    assert!(state.is_cooling_down(t0 + Duration::from_secs(10)));
    assert!(!state.is_cooling_down(t0 + Duration::from_secs(31)));

    // 2nd OOM -> enters cooldown, still within budget (2).
    assert!(!state.record_oom(t0 + Duration::from_secs(31)));
    assert_eq!(state.retries_used(), 2);
    assert!(!state.is_session_failed());

    // 3rd OOM -> exceeds budget (2), marks session failed permanently.
    assert!(state.record_oom(t0 + Duration::from_secs(70)));
    assert!(state.is_session_failed());

    // Zero budget fails immediately on 1st OOM.
    let mut zero = OomRetryState::new(0, Duration::from_secs(30));
    assert!(zero.record_oom(t0));
    assert!(zero.is_session_failed());
}

#[test]
fn prewarm_retry_state_respects_budget() {
    let mut retry = PrewarmRetryState::new(1);
    assert!(retry.can_retry());
    assert!(retry.consume_retry());
    assert!(!retry.can_retry());
    assert!(!retry.consume_retry());
    assert!(retry.is_exhausted());
}

#[test]
fn r75_3_failed_upload_invalidates_backdrop_until_next_publish() {
    let pool = SurfacePool::new(4096, false);
    let surface = GlassSurface::new(
        7,
        Some(SurfaceRole::Panel),
        LookId::LiquidGlass,
        GlassScene::new(Appearance::default(), true, false),
    );
    assert_eq!(surface.effective_look(), LookId::Solid);

    assert!(surface.backdrop().publish(make_capture(&pool)).is_ok());
    assert_eq!(surface.effective_look(), LookId::LiquidGlass);

    // Take pending (simulates upload + lease drop).
    let taken = surface.backdrop().take_pending();
    assert!(matches!(taken, Ok(Some(_))));
    drop(taken);

    // Frame fails after lease drop -> R75-3 invalidation.
    surface.backdrop().mark_unusable();
    assert!(!surface.backdrop().has_backdrop());
    assert_eq!(surface.effective_look(), LookId::Solid);

    // Next delivered capture restores glass.
    assert!(surface.backdrop().publish(make_capture(&pool)).is_ok());
    assert!(surface.backdrop().has_backdrop());
    assert_eq!(surface.effective_look(), LookId::LiquidGlass);
}

#[test]
fn startup_safe_mode_overrides_effective_look_to_solid() {
    assert!(!startup_safe_mode_from_status(Ok(FaultStatus {
        recent: 2,
        safe_mode: false,
    })));
    assert!(startup_safe_mode_from_status(Ok(FaultStatus {
        recent: 3,
        safe_mode: true,
    })));

    let surface = GlassSurface::new(
        11,
        Some(SurfaceRole::Bar),
        LookId::LiquidGlass,
        GlassScene::default(),
    );
    let pool = SurfacePool::new(4096, false);
    assert!(surface.backdrop().publish(make_capture(&pool)).is_ok());
    assert_eq!(surface.effective_look(), LookId::LiquidGlass);

    surface.set_safe_mode(true);
    assert_eq!(surface.effective_look(), LookId::Solid);
}

#[test]
fn retry_device_request_retries_without_optional_features() {
    let mut attempts = Vec::new();
    let res: Result<&'static str, &'static str> = retry_device_request(2, |use_optional| {
        attempts.push(use_optional);
        if attempts.len() < 3 {
            Err("device_failed")
        } else {
            Ok("ok")
        }
    });
    assert_eq!(res, Ok("ok"));
    assert_eq!(attempts, vec![true, false, false]);

    let mut zero_attempts = Vec::new();
    let res_zero: Result<&'static str, &'static str> = retry_device_request(0, |use_optional| {
        zero_attempts.push(use_optional);
        Err("device_failed")
    });
    assert_eq!(res_zero, Err("device_failed"));
    assert_eq!(zero_attempts, vec![true]);
}

#[cfg(feature = "fault-injection")]
#[test]
fn dev_fault_enum_serde_and_guard_round_trip() {
    use ouro_render::config::{DevFault, RenderConfig};
    use ouro_render::fault::{DevFaultGuard, active_fault};

    let variants = [
        (DevFault::None, "none"),
        (DevFault::LookPipeline, "look-pipeline"),
        (DevFault::LookEncode, "look-encode"),
        (DevFault::LookEncodeLive, "look-encode-live"),
        (DevFault::LookLiveCreate, "look-live-create"),
        (DevFault::RunnerEncode, "runner-encode"),
        (DevFault::DeviceDestroy, "device-destroy"),
    ];
    for (variant, expected) in variants {
        assert_eq!(variant.as_str(), expected);
        assert_eq!(DevFault::from_name(expected), Some(variant));
    }

    let cfg = RenderConfig::default();
    assert_eq!(*cfg.dev().fault(), DevFault::None);

    assert_eq!(active_fault(), DevFault::None);
    {
        let _guard = DevFaultGuard::new(DevFault::LookLiveCreate);
        assert_eq!(active_fault(), DevFault::LookLiveCreate);
    }
    assert_eq!(active_fault(), DevFault::None);
}
