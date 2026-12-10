//! Standalone RTX 3090 Vulkan GPU integration tests for `CORE-001` Slice 4 (`#[ignore]`,
//! opt-in on GPU workstation, zero live-display interaction):
//! - Acceptance 13a (`look-pipeline`), 13b (`look-encode`), 13c (`look-encode-live`),
//!   13g (`look-live-create` oversized pyramid)
//! - `R75-3` failed-upload OOM backdrop invalidation & recovery
//! - Acceptance 9 synthetic-backdrop `prewarm` (`look_create == 0`, `pyramid_realloc == 0` on open)

#![cfg(all(feature = "standalone", feature = "fault-injection"))]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use iced_core::{Point, Rectangle, Size};
use iced_wgpu::graphics::Viewport;
use iced_wgpu::primitive::{Pipeline as _, Primitive as _};
use ouro_capture::{
    Captured, DamageRects, LogicalRect, PhysicalRect, PixelFormat, SurfacePool, Transform,
};
use ouro_render::config::DevFault;
use ouro_render::error::{GpuError, GpuErrorKind, RenderErrorKind};
use ouro_render::fault::DevFaultGuard;
use ouro_render::gpu::{
    ErrorPolicy, arm_frame_check, clear_surface_suspect, deliver_frame_error, install_handlers,
    mark_frame_suspect,
};
use ouro_render::looks::LookId;
use ouro_render::pipeline::{GlassPrimitive, OuroPipeline};
use ouro_render::standalone::{AdapterSelection, standalone};
use ouro_render::{
    Appearance, Color, GlassScene, GlassSurface, Material, PrewarmStatus, Rect, ShapeKind,
    ShapeSpec,
};
use ouro_theme::SurfaceRole;

const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Serialises tests in this binary that read/write process-global `ACTIVE_FAULT` or `GLOBAL_LEDGER`.
static GPU_FAULT_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_gpu_fault_test() -> MutexGuard<'static, ()> {
    GPU_FAULT_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn make_scene_with_capsule() -> GlassScene {
    let mut scene = GlassScene::new(Appearance::default(), true, false);
    scene.begin_frame();
    scene.shape(
        1,
        &ShapeSpec {
            rect: Rect::new(16.0, 16.0, 96.0, 48.0),
            kind: ShapeKind::Capsule,
            material: Material::regular(),
            level: 0,
            interactive: false,
            lens: false,
            spring: None,
            fallback: Color::hex(0x171918).with_alpha(0.90),
        },
    );
    scene.end_frame();
    scene
}

fn make_capture(pool: &SurfacePool, size: (u32, u32), rgba: [u8; 4]) -> Captured {
    let stride = size.0 * 4;
    let total = usize::try_from(stride * size.1).unwrap_or(0);
    let writer = pool.try_acquire_write(total, stride);
    assert!(writer.is_ok(), "pool acquire failed");
    let Ok(mut writer) = writer else {
        unreachable!();
    };
    for px in writer.bytes_mut().as_chunks_mut::<4>().0 {
        *px = rgba;
    }
    Captured {
        lease: writer.into_lease(),
        size,
        format: PixelFormat::Rgba8,
        transform: Transform::IDENTITY,
        src: PhysicalRect {
            x: 0,
            y: 0,
            w: size.0,
            h: size.1,
        },
        damage: DamageRects::full(size),
        scale: 1.0,
        logical: LogicalRect {
            x: 0,
            y: 0,
            w: i32::try_from(size.0).unwrap_or(0),
            h: i32::try_from(size.1).unwrap_or(0),
        },
    }
}

fn make_target(device: &wgpu::Device, size: (u32, u32)) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("slice4-test-target"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TARGET_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn init_gpu() -> ouro_render::Gpu {
    let res = standalone(AdapterSelection::default(), wgpu::Features::empty());
    assert!(res.is_ok(), "standalone GPU failed: {res:?}");
    let Ok(gpu) = res else {
        unreachable!();
    };
    gpu
}

/// Minimal test-only `RunnerHooks` adapter exercising the `CORE-006b` / `INTERFACES.md`
/// layer-shell runner contract without depending on `ouro-ui`.
struct TestRunnerHooks {
    dropped_frames: usize,
    presented_frames: usize,
    last_error: Option<GpuError>,
}

impl TestRunnerHooks {
    fn new() -> Self {
        Self {
            dropped_frames: 0,
            presented_frames: 0,
            last_error: None,
        }
    }

    fn render_frame(
        &mut self,
        gpu: &ouro_render::Gpu,
        pipeline: &mut OuroPipeline,
        surface: &Arc<GlassSurface>,
        target_view: &wgpu::TextureView,
        size: (u32, u32),
        scale: f32,
    ) {
        let bounds = Rectangle::new(
            Point::ORIGIN,
            Size::new(size.0 as f32 / scale, size.1 as f32 / scale),
        );
        let viewport = Viewport::with_physical_size(
            Size::new(size.0, size.1),
            iced_core::renderer::Scale {
                window: scale,
                application: 1.0,
            },
        );
        let clip = Rectangle::<u32>::with_size(Size::new(size.0, size.1));

        for attempt in 0..2_u8 {
            let check = arm_frame_check();
            let prim = GlassPrimitive::new(Arc::clone(surface));
            prim.prepare(pipeline, &gpu.device, &gpu.queue, &bounds, &viewport);

            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("test-runner-frame"),
                });
            if surface.effective_look().is_gpu() {
                prim.render(pipeline, &mut encoder, target_view, &clip);
            }

            match check.finish(encoder) {
                Ok(cmd) => {
                    gpu.queue.submit(Some(cmd));
                    pipeline.trim();
                    self.presented_frames += 1;
                    return;
                }
                Err(err) => {
                    self.dropped_frames += 1;
                    self.last_error = Some(err);
                    if attempt == 0 {
                        mark_frame_suspect();
                    }
                    pipeline.trim();
                }
            }
        }
    }
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090)"]
fn gpu_13a_look_pipeline_isolated_by_scoped() {
    let _lock = lock_gpu_fault_test();
    let gpu = init_gpu();
    let uncaptured = Arc::new(AtomicUsize::new(0));
    let uncaptured_clone = Arc::clone(&uncaptured);
    let policy = ErrorPolicy::with_fault_handler(Arc::new(move |_, _| {
        uncaptured_clone.fetch_add(1, Ordering::SeqCst);
    }));
    assert!(install_handlers(&gpu.device, &gpu.info, &policy).is_ok());
    assert!(install_handlers(&gpu.device, &gpu.info, &policy).is_err());

    let mut pipeline = OuroPipeline::with_gpu(gpu.clone(), TARGET_FORMAT);
    let surface = GlassSurface::new(
        1301,
        Some(SurfaceRole::Panel),
        LookId::LiquidGlass,
        make_scene_with_capsule(),
    );
    let pool = SurfacePool::new(128 * 128 * 4 * 2, false);
    assert!(
        surface
            .backdrop()
            .publish(make_capture(&pool, (128, 128), [40, 80, 120, 255]))
            .is_ok()
    );

    let _fault = DevFaultGuard::new(DevFault::LookPipeline);
    let bounds = Rectangle::new(Point::ORIGIN, Size::new(128.0, 128.0));
    let viewport =
        Viewport::with_physical_size(Size::new(128, 128), iced_core::renderer::Scale::default());
    GlassPrimitive::new(Arc::clone(&surface)).prepare(
        &mut pipeline,
        &gpu.device,
        &gpu.queue,
        &bounds,
        &viewport,
    );
    pipeline.trim();

    assert!(surface.stats().failed_look());
    assert_eq!(surface.effective_look(), LookId::Solid);
    assert_eq!(uncaptured.load(Ordering::SeqCst), 0);
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090)"]
fn gpu_13b_look_encode_isolated_by_validation_frame() {
    let _lock = lock_gpu_fault_test();
    let gpu = init_gpu();
    let uncaptured = Arc::new(AtomicUsize::new(0));
    let uncaptured_clone = Arc::clone(&uncaptured);
    let policy = ErrorPolicy::with_fault_handler(Arc::new(move |_, _| {
        uncaptured_clone.fetch_add(1, Ordering::SeqCst);
    }));
    assert!(install_handlers(&gpu.device, &gpu.info, &policy).is_ok());

    let mut pipeline = OuroPipeline::with_gpu(gpu.clone(), TARGET_FORMAT);
    let surface = GlassSurface::new(
        1302,
        Some(SurfaceRole::Panel),
        LookId::LiquidGlass,
        make_scene_with_capsule(),
    );
    assert!(surface.prewarm((128, 128), 1.0).is_ok());

    let _fault = DevFaultGuard::new(DevFault::LookEncode);
    let bounds = Rectangle::new(Point::ORIGIN, Size::new(128.0, 128.0));
    let viewport =
        Viewport::with_physical_size(Size::new(128, 128), iced_core::renderer::Scale::default());
    GlassPrimitive::new(Arc::clone(&surface)).prepare(
        &mut pipeline,
        &gpu.device,
        &gpu.queue,
        &bounds,
        &viewport,
    );
    pipeline.trim();

    assert_eq!(
        surface.prewarm_status(),
        PrewarmStatus::Failed(RenderErrorKind::GpuValidation)
    );
    assert_eq!(surface.effective_look(), LookId::Solid);
    assert_eq!(surface.stats().frames(), 0);
    assert_eq!(uncaptured.load(Ordering::SeqCst), 0);
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090)"]
fn gpu_13c_look_encode_live_layer_shell_runner_hooks() {
    let _lock = lock_gpu_fault_test();
    let gpu = init_gpu();
    let uncaptured = Arc::new(AtomicUsize::new(0));
    let uncaptured_clone = Arc::clone(&uncaptured);
    let policy = ErrorPolicy::with_fault_handler(Arc::new(move |_, _| {
        uncaptured_clone.fetch_add(1, Ordering::SeqCst);
    }));
    assert!(install_handlers(&gpu.device, &gpu.info, &policy).is_ok());

    let mut pipeline = OuroPipeline::with_gpu(gpu.clone(), TARGET_FORMAT);
    let surface = GlassSurface::new(
        1303,
        Some(SurfaceRole::Panel),
        LookId::LiquidGlass,
        make_scene_with_capsule(),
    );
    let pool = SurfacePool::new(128 * 128 * 4 * 2, false);
    assert!(
        surface
            .backdrop()
            .publish(make_capture(&pool, (128, 128), [20, 140, 200, 255]))
            .is_ok()
    );
    let (_tex, target_view) = make_target(&gpu.device, (128, 128));
    let mut runner = TestRunnerHooks::new();

    runner.render_frame(&gpu, &mut pipeline, &surface, &target_view, (128, 128), 1.0);
    assert_eq!(runner.dropped_frames, 0);
    assert_eq!(runner.presented_frames, 1);

    let _fault = DevFaultGuard::new(DevFault::LookEncodeLive);
    runner.render_frame(&gpu, &mut pipeline, &surface, &target_view, (128, 128), 1.0);

    assert_eq!(runner.dropped_frames, 1);
    assert_eq!(runner.presented_frames, 2);
    assert_eq!(surface.effective_look(), LookId::Solid);
    assert_eq!(uncaptured.load(Ordering::SeqCst), 0);
    clear_surface_suspect(surface.key());
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090)"]
fn gpu_13g_look_live_create_oversized_pyramid_isolated() {
    let _lock = lock_gpu_fault_test();
    let gpu = init_gpu();
    let uncaptured = Arc::new(AtomicUsize::new(0));
    let uncaptured_clone = Arc::clone(&uncaptured);
    let policy = ErrorPolicy::with_fault_handler(Arc::new(move |_, _| {
        uncaptured_clone.fetch_add(1, Ordering::SeqCst);
    }));
    assert!(install_handlers(&gpu.device, &gpu.info, &policy).is_ok());

    let mut pipeline = OuroPipeline::with_gpu(gpu.clone(), TARGET_FORMAT);
    let surface = GlassSurface::new(
        1307,
        Some(SurfaceRole::Panel),
        LookId::LiquidGlass,
        make_scene_with_capsule(),
    );
    let pool = SurfacePool::new(128 * 128 * 4 * 2, false);
    assert!(
        surface
            .backdrop()
            .publish(make_capture(&pool, (128, 128), [50, 90, 150, 255]))
            .is_ok()
    );
    let (_tex, target_view) = make_target(&gpu.device, (128, 128));
    let mut runner = TestRunnerHooks::new();

    runner.render_frame(&gpu, &mut pipeline, &surface, &target_view, (128, 128), 1.0);
    assert_eq!(runner.dropped_frames, 0);

    let _fault = DevFaultGuard::new(DevFault::LookLiveCreate);
    runner.render_frame(&gpu, &mut pipeline, &surface, &target_view, (128, 128), 1.0);

    assert_eq!(runner.dropped_frames, 1);
    assert_eq!(runner.presented_frames, 2);
    assert_eq!(surface.effective_look(), LookId::Solid);
    assert_eq!(uncaptured.load(Ordering::SeqCst), 0);

    assert!(runner.last_error.is_some());
    if let Some(err) = runner.last_error.as_ref() {
        assert_eq!(err.kind(), GpuErrorKind::Validation);
        let msg = err.message();
        assert!(
            msg.contains("create_texture") || msg.contains("Device::create_texture"),
            "expected create_texture in error, got: {msg}"
        );
        assert!(
            msg.contains("liquid-rust pyramid"),
            "expected `liquid-rust pyramid` label in error, got: {msg}"
        );
    }
    clear_surface_suspect(surface.key());
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090)"]
fn gpu_r75_3_oom_backdrop_invalidation_and_recovery() {
    let _lock = lock_gpu_fault_test();
    let gpu = init_gpu();
    let mut pipeline =
        OuroPipeline::with_retry_budget(gpu.clone(), TARGET_FORMAT, 3, Duration::ZERO, 1);

    let surface = GlassSurface::new(
        1308,
        Some(SurfaceRole::Panel),
        LookId::LiquidGlass,
        make_scene_with_capsule(),
    );
    let pool = SurfacePool::new(64 * 64 * 4 * 2, false);
    assert!(
        surface
            .backdrop()
            .publish(make_capture(&pool, (64, 64), [10, 20, 30, 255]))
            .is_ok()
    );

    let bounds = Rectangle::new(Point::ORIGIN, Size::new(64.0, 64.0));
    let viewport =
        Viewport::with_physical_size(Size::new(64, 64), iced_core::renderer::Scale::default());
    let (_tex, target_view) = make_target(&gpu.device, (64, 64));
    let clip = Rectangle::<u32>::with_size(Size::new(64, 64));

    let check = arm_frame_check();
    GlassPrimitive::new(Arc::clone(&surface)).prepare(
        &mut pipeline,
        &gpu.device,
        &gpu.queue,
        &bounds,
        &viewport,
    );
    // Lease must already be returned to the 2-slot pool immediately after prepare.
    let probe1 = pool.try_acquire_write(64 * 64 * 4, 64 * 4);
    let probe2 = pool.try_acquire_write(64 * 64 * 4, 64 * 4);
    assert!(probe1.is_ok() && probe2.is_ok());
    drop(probe1);
    drop(probe2);

    assert!(deliver_frame_error(GpuError::out_of_memory("injected frame OOM")).is_ok());
    let encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let finish_res = check.finish(encoder);
    assert!(finish_res.is_err());
    if let Err(err) = finish_res {
        assert_eq!(err.kind(), GpuErrorKind::OutOfMemory);
        mark_frame_suspect();
        pipeline.handle_frame_error(&surface, &err, true);
    }
    pipeline.trim();

    assert!(!surface.backdrop().has_backdrop());
    assert_eq!(surface.effective_look(), LookId::Solid);

    // Next delivered capture arrives -> full upload and glass returns!
    clear_surface_suspect(surface.key());
    assert!(
        surface
            .backdrop()
            .publish(make_capture(&pool, (64, 64), [200, 120, 40, 255]))
            .is_ok()
    );
    assert!(surface.backdrop().has_backdrop());
    assert_eq!(surface.effective_look(), LookId::LiquidGlass);

    let check2 = arm_frame_check();
    let prim = GlassPrimitive::new(Arc::clone(&surface));
    prim.prepare(&mut pipeline, &gpu.device, &gpu.queue, &bounds, &viewport);
    let mut enc2 = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    prim.render(&pipeline, &mut enc2, &target_view, &clip);
    let cmd_res = check2.finish(enc2);
    assert!(cmd_res.is_ok(), "recovery frame failed: {cmd_res:?}");
    if let Ok(cmd) = cmd_res {
        gpu.queue.submit(Some(cmd));
    }
    pipeline.trim();
    assert_eq!(surface.effective_look(), LookId::LiquidGlass);
    assert!(surface.stats().frames() >= 1);
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090)"]
fn gpu_acceptance9_synthetic_backdrop_prewarm_zero_open_creates() {
    let _lock = lock_gpu_fault_test();
    let gpu = init_gpu();
    let mut pipeline = OuroPipeline::with_gpu(gpu.clone(), TARGET_FORMAT);
    let surface = GlassSurface::new(
        1309,
        Some(SurfaceRole::Panel),
        LookId::LiquidGlass,
        make_scene_with_capsule(),
    );

    let size = (256, 256);
    let scale = 2.0_f32;
    assert_eq!(surface.effective_look(), LookId::Solid);
    assert!(surface.prewarm(size, scale).is_ok());
    assert_eq!(surface.effective_look(), LookId::LiquidGlass);

    let bounds = Rectangle::new(Point::ORIGIN, Size::new(128.0, 128.0));
    let viewport = Viewport::with_physical_size(
        Size::new(size.0, size.1),
        iced_core::renderer::Scale {
            window: scale,
            application: 1.0,
        },
    );
    GlassPrimitive::new(Arc::clone(&surface)).prepare(
        &mut pipeline,
        &gpu.device,
        &gpu.queue,
        &bounds,
        &viewport,
    );
    pipeline.trim();

    assert_eq!(surface.prewarm_status(), PrewarmStatus::Ready);
    assert_eq!(surface.effective_look(), LookId::Solid);
    let creates_after_prewarm = pipeline.look_creates();
    let reallocs_after_prewarm = pipeline.surface_pyramid_reallocs(surface.key());
    assert_eq!(creates_after_prewarm, 1);

    let pool = SurfacePool::new(size.0 as usize * size.1 as usize * 4 * 2, false);
    assert!(
        surface
            .backdrop()
            .publish(make_capture(&pool, size, [30, 60, 90, 255]))
            .is_ok()
    );
    assert_eq!(surface.effective_look(), LookId::LiquidGlass);

    let (_tex, target_view) = make_target(&gpu.device, size);
    let mut runner = TestRunnerHooks::new();
    runner.render_frame(&gpu, &mut pipeline, &surface, &target_view, size, scale);

    assert_eq!(runner.presented_frames, 1);
    assert_eq!(runner.dropped_frames, 0);
    assert_eq!(pipeline.look_creates() - creates_after_prewarm, 0);
    assert_eq!(
        pipeline.surface_pyramid_reallocs(surface.key()) - reallocs_after_prewarm,
        0
    );
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090)"]
fn gpu_simultaneous_standalone_devices_distinct_handlers() {
    let gpu_a = init_gpu();
    let gpu_b = init_gpu();
    let policy = ErrorPolicy::with_fault_handler(Arc::new(|_, _| {}));

    assert!(install_handlers(&gpu_a.device, &gpu_a.info, &policy).is_ok());
    assert!(install_handlers(&gpu_b.device, &gpu_b.info, &policy).is_ok());
    assert!(install_handlers(&gpu_a.device, &gpu_a.info, &policy).is_err());
    assert!(install_handlers(&gpu_b.device, &gpu_b.info, &policy).is_err());
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090)"]
fn gpu_prewarm_retry_budget_exhaustion_refuses_reattempt() {
    let _lock = lock_gpu_fault_test();
    let gpu = init_gpu();
    let mut pipeline =
        OuroPipeline::with_retry_budget(gpu.clone(), TARGET_FORMAT, 3, Duration::ZERO, 1);
    let surface = GlassSurface::new(
        1310,
        Some(SurfaceRole::Panel),
        LookId::LiquidGlass,
        make_scene_with_capsule(),
    );
    let bounds = Rectangle::new(Point::ORIGIN, Size::new(128.0, 128.0));
    let viewport =
        Viewport::with_physical_size(Size::new(128, 128), iced_core::renderer::Scale::default());

    {
        let _fault = DevFaultGuard::new(DevFault::LookEncode);
        // Attempt 1 (initial) fails and consumes the 1 allowed retry.
        assert!(surface.prewarm((128, 128), 1.0).is_ok());
        GlassPrimitive::new(Arc::clone(&surface)).prepare(
            &mut pipeline,
            &gpu.device,
            &gpu.queue,
            &bounds,
            &viewport,
        );
        pipeline.trim();
        assert_eq!(
            surface.prewarm_status(),
            PrewarmStatus::Failed(RenderErrorKind::GpuValidation)
        );
        assert_eq!(pipeline.look_creates(), 1);

        // Attempt 2 (retry 1) fails and exhausts the budget.
        assert!(surface.prewarm((128, 128), 1.0).is_ok());
        GlassPrimitive::new(Arc::clone(&surface)).prepare(
            &mut pipeline,
            &gpu.device,
            &gpu.queue,
            &bounds,
            &viewport,
        );
        pipeline.trim();
        assert_eq!(
            surface.prewarm_status(),
            PrewarmStatus::Failed(RenderErrorKind::GpuValidation)
        );
        assert_eq!(pipeline.look_creates(), 2);
    }

    // Attempt 3 (beyond render.retry.prewarm = 1) must be refused without re-attempting GPU look creation.
    assert!(surface.prewarm((128, 128), 1.0).is_ok());
    GlassPrimitive::new(Arc::clone(&surface)).prepare(
        &mut pipeline,
        &gpu.device,
        &gpu.queue,
        &bounds,
        &viewport,
    );
    pipeline.trim();
    assert_eq!(
        surface.prewarm_status(),
        PrewarmStatus::Failed(RenderErrorKind::GpuValidation)
    );
    assert_eq!(pipeline.look_creates(), 2);
    assert!(surface.stats().failed_look());
    assert_eq!(surface.effective_look(), LookId::Solid);
}
