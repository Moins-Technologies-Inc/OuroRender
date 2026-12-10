//! Standalone RTX 3090 Vulkan GPU subprocess tests for `CORE-001` Slice 4 (`#[ignore]`):
//! - Acceptance 13d (`look-encode-live` uncaptured -> exit 75)
//! - Acceptance 13e (`runner-encode` double failure -> exit 75; `device-destroy` -> exit 75)
//! - Acceptance 13f (3 faults in 10 min -> safe mode `solid`; fresh `XDG_RUNTIME_DIR` -> glass)

#![cfg(all(feature = "standalone", feature = "fault-injection"))]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use iced_core::{Point, Rectangle, Size};
use iced_wgpu::graphics::Viewport;
use iced_wgpu::primitive::{Pipeline as _, Primitive as _};
use ouro_capture::{
    Captured, DamageRects, LogicalRect, PhysicalRect, PixelFormat, SurfacePool, Transform,
};
use ouro_render::config::RenderConfig;
use ouro_render::fault::inject_incompatible_encode_error;
use ouro_render::gpu::{
    ErrorPolicy, arm_frame_check, check_startup_safe_mode, install_handlers, lost,
    mark_frame_suspect,
};
use ouro_render::looks::LookId;
use ouro_render::pipeline::{GlassPrimitive, OuroPipeline};
use ouro_render::standalone::{AdapterSelection, standalone};
use ouro_render::status::RenderStatus;
use ouro_render::{
    Appearance, Color, GlassScene, GlassSurface, Material, Rect, ShapeKind, ShapeSpec,
};
use ouro_theme::SurfaceRole;

const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn init_gpu() -> ouro_render::Gpu {
    let res = standalone(AdapterSelection::default(), wgpu::Features::empty());
    assert!(res.is_ok(), "standalone GPU failed: {res:?}");
    let Ok(gpu) = res else {
        unreachable!();
    };
    gpu
}

fn make_capture(pool: &SurfacePool, size: (u32, u32), rgba: [u8; 4]) -> Captured {
    let stride = size.0 * 4;
    let total = usize::try_from(stride * size.1).unwrap_or(0);
    let writer = pool.try_acquire_write(total, stride);
    assert!(writer.is_ok());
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
        label: Some("slice4-exit75-target"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TARGET_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn fresh_runtime_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ouro-render-s4-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    drop(std::fs::remove_dir_all(&dir));
    assert!(std::fs::create_dir_all(&dir).is_ok());
    assert!(std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).is_ok());
    dir
}

fn run_subproc(test_name: &str, runtime_dir: &Path) -> std::process::Output {
    let exe = std::env::current_exe();
    assert!(exe.is_ok());
    let Ok(exe) = exe else {
        unreachable!();
    };
    let out = Command::new(exe)
        .arg("--exact")
        .arg(test_name)
        .arg("--ignored")
        .arg("--nocapture")
        .env("XDG_RUNTIME_DIR", runtime_dir)
        .env("OURO_RENDER_SUBPROC", "1")
        .output();
    assert!(out.is_ok(), "failed to spawn {test_name}: {out:?}");
    let Ok(out) = out else {
        unreachable!();
    };
    out
}

fn count_fault_lines(runtime_dir: &Path) -> usize {
    let ouro_dir = runtime_dir.join("ouro");
    let Ok(entries) = std::fs::read_dir(&ouro_dir) else {
        return 0;
    };
    let mut total = 0usize;
    for entry in entries.flatten() {
        if entry.file_name().to_string_lossy().ends_with(".gpu-faults")
            && let Ok(text) = std::fs::read_to_string(entry.path())
        {
            total += text.lines().filter(|l| !l.trim().is_empty()).count();
        }
    }
    total
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090)"]
fn gpu_13d_13e_13f_exit75_and_safe_mode_subprocesses() {
    let dir_13d = fresh_runtime_dir("13d");
    let out_13d = run_subproc("gpu_subproc_13d_uncaptured", &dir_13d);
    let combined_13d = format!(
        "{}{}",
        String::from_utf8_lossy(&out_13d.stdout),
        String::from_utf8_lossy(&out_13d.stderr)
    );
    assert_eq!(out_13d.status.code(), Some(75), "13d: {combined_13d}");
    assert!(!combined_13d.contains("panicked at"));
    assert_eq!(count_fault_lines(&dir_13d), 1);
    drop(std::fs::remove_dir_all(&dir_13d));

    let dir_13e_run = fresh_runtime_dir("13e-runner");
    let out_13e_run = run_subproc("gpu_subproc_13e_runner_encode", &dir_13e_run);
    let combined_run = format!(
        "{}{}",
        String::from_utf8_lossy(&out_13e_run.stdout),
        String::from_utf8_lossy(&out_13e_run.stderr)
    );
    assert_eq!(out_13e_run.status.code(), Some(75), "13e: {combined_run}");
    assert!(!combined_run.contains("panicked at"));
    assert_eq!(count_fault_lines(&dir_13e_run), 1);
    drop(std::fs::remove_dir_all(&dir_13e_run));

    let dir_13f = fresh_runtime_dir("13f");
    for i in 1..=3_u8 {
        let out = run_subproc("gpu_subproc_13e_device_destroy", &dir_13f);
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out.status.code(), Some(75), "13e/13f #{i}: {combined}");
        assert!(!combined.contains("panicked at"));
    }
    assert_eq!(count_fault_lines(&dir_13f), 3);

    let out_safe = run_subproc("gpu_subproc_13f_expect_safe_mode", &dir_13f);
    assert!(
        out_safe.status.success(),
        "13f safe mode failed: {}",
        String::from_utf8_lossy(&out_safe.stderr)
    );
    drop(std::fs::remove_dir_all(&dir_13f));

    let dir_fresh = fresh_runtime_dir("13f-fresh");
    let out_fresh = run_subproc("gpu_subproc_13f_expect_normal_mode", &dir_fresh);
    assert!(
        out_fresh.status.success(),
        "13f fresh dir failed: {}",
        String::from_utf8_lossy(&out_fresh.stderr)
    );
    drop(std::fs::remove_dir_all(&dir_fresh));
}

#[test]
#[ignore = "subprocess helper for gpu_13d_13e_13f_exit75_and_safe_mode_subprocesses"]
fn gpu_subproc_13d_uncaptured() {
    if std::env::var_os("OURO_RENDER_SUBPROC").is_none() {
        return;
    }
    let gpu = init_gpu();
    assert!(install_handlers(&gpu.device, &gpu.info, &ErrorPolicy::production()).is_ok());

    let (_tex, target_view) = make_target(&gpu.device, (64, 64));
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    inject_incompatible_encode_error(
        &gpu.device,
        &mut encoder,
        &target_view,
        TARGET_FORMAT,
        "ouro-fault-13d-uncaptured",
    );
    drop(encoder.finish());
    drop(gpu.device.poll(wgpu::PollType::wait_indefinitely()));
}

#[test]
#[ignore = "subprocess helper for gpu_13d_13e_13f_exit75_and_safe_mode_subprocesses"]
fn gpu_subproc_13e_runner_encode() {
    if std::env::var_os("OURO_RENDER_SUBPROC").is_none() {
        return;
    }
    let gpu = init_gpu();
    assert!(install_handlers(&gpu.device, &gpu.info, &ErrorPolicy::production()).is_ok());

    let mut pipeline = OuroPipeline::with_gpu(gpu.clone(), TARGET_FORMAT);
    let mut scene = GlassScene::new(Appearance::default(), true, false);
    scene.begin_frame();
    scene.shape(
        1,
        &ShapeSpec {
            rect: Rect::new(8.0, 8.0, 48.0, 48.0),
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
    let surface = GlassSurface::new(1305, Some(SurfaceRole::Panel), LookId::LiquidGlass, scene);
    let pool = SurfacePool::new(64 * 64 * 4 * 2, false);
    assert!(
        surface
            .backdrop()
            .publish(make_capture(&pool, (64, 64), [10, 20, 30, 255]))
            .is_ok()
    );
    let (_tex, target_view) = make_target(&gpu.device, (64, 64));
    let bounds = Rectangle::new(Point::ORIGIN, Size::new(64.0, 64.0));
    let viewport =
        Viewport::with_physical_size(Size::new(64, 64), iced_core::renderer::Scale::default());
    let clip = Rectangle::<u32>::with_size(Size::new(64, 64));

    for attempt in 0..2_u8 {
        let check = arm_frame_check();
        let prim = GlassPrimitive::new(Arc::clone(&surface));
        prim.prepare(&mut pipeline, &gpu.device, &gpu.queue, &bounds, &viewport);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        if surface.effective_look().is_gpu() {
            prim.render(&pipeline, &mut encoder, &target_view, &clip);
        }
        inject_incompatible_encode_error(
            &gpu.device,
            &mut encoder,
            &target_view,
            TARGET_FORMAT,
            "ouro-fault-runner-encode",
        );
        if check.finish(encoder).is_err() {
            if attempt == 0 {
                mark_frame_suspect();
                pipeline.trim();
            } else {
                drop(ouro_runtime::gpu_faults::record("gpu frame failed twice"));
                ouro_runtime::exit_for_restart("gpu frame failed twice");
            }
        }
    }
}

#[test]
#[ignore = "subprocess helper for gpu_13d_13e_13f_exit75_and_safe_mode_subprocesses"]
fn gpu_subproc_13e_device_destroy() {
    if std::env::var_os("OURO_RENDER_SUBPROC").is_none() {
        return;
    }
    let gpu = init_gpu();
    assert!(install_handlers(&gpu.device, &gpu.info, &ErrorPolicy::production()).is_ok());
    assert!(!lost());

    gpu.device.destroy();
    drop(gpu.device.poll(wgpu::PollType::wait_indefinitely()));
    assert!(lost());
    drop(ouro_runtime::gpu_faults::record("gpu device lost"));
    ouro_runtime::exit_for_restart("gpu device lost");
}

#[test]
#[ignore = "subprocess helper for gpu_13d_13e_13f_exit75_and_safe_mode_subprocesses"]
fn gpu_subproc_13f_expect_safe_mode() {
    if std::env::var_os("OURO_RENDER_SUBPROC").is_none() {
        return;
    }
    assert!(check_startup_safe_mode());
    let cfg = RenderConfig::default();
    let status = RenderStatus::collect(
        &cfg,
        ouro_runtime::gpu_faults::status(),
        Vec::new(),
        Vec::new(),
    );
    assert!(status.safe_mode.active);
    assert_eq!(status.effective_look, LookId::Solid);

    let surface = GlassSurface::new(
        1306,
        Some(SurfaceRole::Bar),
        LookId::LiquidGlass,
        GlassScene::default(),
    );
    let pool = SurfacePool::new(64 * 64 * 4 * 2, false);
    assert!(
        surface
            .backdrop()
            .publish(make_capture(&pool, (64, 64), [1, 2, 3, 255]))
            .is_ok()
    );
    assert_eq!(surface.effective_look(), LookId::Solid);
}

#[test]
#[ignore = "subprocess helper for gpu_13d_13e_13f_exit75_and_safe_mode_subprocesses"]
fn gpu_subproc_13f_expect_normal_mode() {
    if std::env::var_os("OURO_RENDER_SUBPROC").is_none() {
        return;
    }
    assert!(!check_startup_safe_mode());
    let cfg = RenderConfig::default();
    let status = RenderStatus::collect(
        &cfg,
        ouro_runtime::gpu_faults::status(),
        Vec::new(),
        Vec::new(),
    );
    assert!(!status.safe_mode.active);
    assert_eq!(status.effective_look, LookId::LiquidGlass);

    let surface = GlassSurface::new(
        1306,
        Some(SurfaceRole::Bar),
        LookId::LiquidGlass,
        GlassScene::default(),
    );
    let pool = SurfacePool::new(64 * 64 * 4 * 2, false);
    assert!(
        surface
            .backdrop()
            .publish(make_capture(&pool, (64, 64), [1, 2, 3, 255]))
            .is_ok()
    );
    assert_eq!(surface.effective_look(), LookId::LiquidGlass);
}
