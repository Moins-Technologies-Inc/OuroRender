//! Hermetic unit tests for `CORE-001` Slice 5:
//! - `render.release_unused_after_s` (including `0` = next `trim`)
//! - `render.keep_hidden_state` retention for hidden / pre-warmed surfaces
//! - `render.gpu_timing` (`Off`, `Sampled` 1-in-60, `Always`) cadence & ring slot arithmetic

#![cfg(feature = "gpu")]

use std::time::{Duration, Instant};

use ouro_render::config::{GpuTimingMode, RenderConfig};
use ouro_render::lifecycle::{LifecyclePolicy, SurfaceLifecycle};
use ouro_render::looks::LookId;
use ouro_render::timing::{
    REQUIRED_TIMESTAMP_FEATURES, SAMPLED_CADENCE, TIMESTAMP_RING_SIZE, should_sample_frame,
    timestamp_delta_ns,
};

#[test]
fn release_unused_after_zero_evicts_on_next_trim() {
    let policy = LifecyclePolicy::new(Duration::ZERO, true);
    let mut lc = SurfaceLifecycle::new();
    let t0 = Instant::now();

    assert!(!lc.evaluate_trim(t0, policy, true, LookId::LiquidGlass, false, false));
    assert!(lc.evaluate_trim(t0, policy, true, LookId::Solid, false, false));
    assert_eq!(lc.evictions(), 1);
}

#[test]
fn release_unused_after_delay_waits_for_full_window() {
    let policy = LifecyclePolicy::new(Duration::from_secs(30), true);
    let mut lc = SurfaceLifecycle::new();
    let t0 = Instant::now();

    assert!(!lc.evaluate_trim(t0, policy, true, LookId::Solid, false, false));
    assert!(!lc.evaluate_trim(
        t0 + Duration::from_secs(29),
        policy,
        true,
        LookId::Solid,
        false,
        false,
    ));
    assert!(lc.evaluate_trim(
        t0 + Duration::from_secs(30),
        policy,
        true,
        LookId::Solid,
        false,
        false,
    ));
    assert_eq!(lc.evictions(), 1);
}

#[test]
fn returning_to_gpu_look_resets_eviction_timer() {
    let policy = LifecyclePolicy::new(Duration::from_secs(30), true);
    let mut lc = SurfaceLifecycle::new();
    let t0 = Instant::now();

    assert!(!lc.evaluate_trim(t0, policy, true, LookId::Solid, false, false));
    assert!(!lc.evaluate_trim(
        t0 + Duration::from_secs(20),
        policy,
        true,
        LookId::LiquidGlass,
        false,
        false,
    ));
    assert!(!lc.evaluate_trim(
        t0 + Duration::from_secs(40),
        policy,
        true,
        LookId::Solid,
        false,
        false,
    ));
    assert!(lc.evaluate_trim(
        t0 + Duration::from_secs(70),
        policy,
        true,
        LookId::Solid,
        false,
        false,
    ));
}

#[test]
fn keep_hidden_state_retains_or_evicts_hidden_surface() {
    let keep = LifecyclePolicy::new(Duration::ZERO, true);
    let drop_hidden = LifecyclePolicy::new(Duration::ZERO, false);
    let mut lc = SurfaceLifecycle::new();
    let t0 = Instant::now();

    assert!(!lc.evaluate_trim(t0, keep, true, LookId::LiquidGlass, true, false));
    assert!(lc.evaluate_trim(t0, drop_hidden, true, LookId::LiquidGlass, true, false));
    assert_eq!(lc.evictions(), 1);
}

#[test]
fn policy_reads_defaults_from_render_config() {
    let cfg = RenderConfig::default();
    let policy = LifecyclePolicy::from_config(&cfg);
    assert_eq!(policy.release_unused_after(), Duration::from_secs(30));
    assert!(policy.keep_hidden_state());
}

#[test]
fn gpu_timing_cadence_matches_off_sampled_and_always() {
    assert_eq!(TIMESTAMP_RING_SIZE, 16);
    assert_eq!(SAMPLED_CADENCE, 60);
    assert!(REQUIRED_TIMESTAMP_FEATURES.contains(wgpu::Features::TIMESTAMP_QUERY));
    assert!(REQUIRED_TIMESTAMP_FEATURES.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS));

    for frame in 0..180_u64 {
        assert!(!should_sample_frame(GpuTimingMode::Off, frame));
        assert!(should_sample_frame(GpuTimingMode::Always, frame));
        assert_eq!(
            should_sample_frame(GpuTimingMode::Sampled, frame),
            frame.is_multiple_of(60)
        );
    }
}

#[test]
fn timestamp_delta_converts_ticks_with_period_and_saturates() {
    assert_eq!(timestamp_delta_ns(100, 200, 1.0), 100);
    assert_eq!(timestamp_delta_ns(100, 200, 10.5), 1050);
    assert_eq!(timestamp_delta_ns(200, 100, 1.0), 0);
    assert_eq!(timestamp_delta_ns(100, 200, -1.0), 0);
    assert_eq!(timestamp_delta_ns(100, 200, f32::NAN), 0);
}
