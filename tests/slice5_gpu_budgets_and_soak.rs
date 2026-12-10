//! Opt-in `#[ignore]` RTX 3090 GPU verification suites & idle probe for `CORE-001` Slice 5
//! (acceptances 7, 8, 10, 12, 16).
//!
//! All GPU tests run strictly offscreen via `ouro_render::standalone` on Vulkan (never touching
//! any live Wayland/Hyprland display).

#![cfg(feature = "standalone")]

use std::sync::Arc;
use std::time::{Duration, Instant};

use iced_core::{Point, Rectangle, Size};
use iced_wgpu::graphics::Viewport;
use iced_wgpu::primitive::{Pipeline as _, Primitive as _};
use ouro_capture::{
    Captured, DamageRects, LogicalRect, PhysicalRect, PixelFormat, SurfacePool, Transform,
};
use ouro_render::config::{AdapterPreference, GpuTimingMode};
use ouro_render::lifecycle::LifecyclePolicy;
use ouro_render::looks::LookId;
use ouro_render::pipeline::{GlassPrimitive, OuroPipeline};
use ouro_render::standalone::{AdapterSelection, standalone};
use ouro_render::timing::REQUIRED_TIMESTAMP_FEATURES;
use ouro_render::{
    Appearance, BaseTint, Color, GlassScene, GlassSurface, Material, Rect, ShapeKind, ShapeSpec,
    SurfaceHandle,
};
use ouro_theme::SurfaceRole;

fn read_rss_kib() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let num = rest.split_whitespace().next()?;
            return num.parse::<u64>().ok();
        }
    }
    None
}

fn read_voluntary_ctxt_switches() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("voluntary_ctxt_switches:") {
            return rest.trim().parse::<u64>().ok();
        }
    }
    None
}

fn percentile_us(samples_ns: &mut [u64], pct: f64) -> f64 {
    if samples_ns.is_empty() {
        return 0.0;
    }
    samples_ns.sort_unstable();
    let idx = ((samples_ns.len() as f64 - 1.0) * pct / 100.0).round() as usize;
    let clamped = idx.min(samples_ns.len().saturating_sub(1));
    samples_ns.get(clamped).copied().unwrap_or(0) as f64 / 1_000.0
}

fn make_target(device: &wgpu::Device, size_px: (u32, u32)) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("slice5-offscreen-target"),
        size: wgpu::Extent3d {
            width: size_px.0,
            height: size_px.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn publish_gradient_backdrop(surface: &SurfaceHandle, size_px: (u32, u32), scale: f32) {
    let stride = size_px.0 * 4;
    let total = (stride * size_px.1) as usize;
    let pool = SurfacePool::new(total.saturating_mul(2).max(16 * 1024 * 1024), false);
    publish_gradient_backdrop_from_pool(&pool, surface, size_px, scale);
}

fn publish_gradient_backdrop_from_pool(
    pool: &SurfacePool,
    surface: &SurfaceHandle,
    size_px: (u32, u32),
    scale: f32,
) {
    let stride = size_px.0 * 4;
    let total = (stride * size_px.1) as usize;
    let mut writer = match pool.try_acquire_write(total, stride) {
        Ok(w) => w,
        Err(err) => panic!("SurfacePool::try_acquire_write failed: {err}"),
    };
    let slice = writer.bytes_mut();
    for (idx, px) in slice.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let v = u8::try_from(idx % 256).unwrap_or(0);
        px[0] = v;
        px[1] = v.wrapping_mul(3);
        px[2] = 0x80;
        px[3] = 0xFF;
    }
    let captured = Captured {
        lease: writer.into_lease(),
        size: size_px,
        format: PixelFormat::Bgrx8,
        transform: Transform::IDENTITY,
        src: PhysicalRect {
            x: 0,
            y: 0,
            w: size_px.0,
            h: size_px.1,
        },
        damage: DamageRects::full(size_px),
        scale,
        logical: LogicalRect {
            x: 0,
            y: 0,
            w: (size_px.0 as f32 / scale).round() as i32,
            h: (size_px.1 as f32 / scale).round() as i32,
        },
    };
    assert!(surface.backdrop().publish(captured).is_ok());
}

fn populate_scene(scene: &mut GlassScene, count: u32, logical: (f32, f32), full_panel: bool) {
    scene.begin_frame();
    if full_panel {
        scene.shape(
            1,
            &ShapeSpec {
                rect: Rect::new(0.0, 0.0, logical.0, logical.1),
                kind: ShapeKind::Rounded(19.0),
                material: Material::regular(),
                level: 0,
                interactive: false,
                lens: false,
                spring: None,
                fallback: Color::hex(0x171918).with_alpha(0.90),
            },
        );
    }
    let cols = (count as f32).sqrt().ceil().max(1.0) as u32;
    let rows = count.div_ceil(cols).max(1);
    let cell_w = ((logical.0 - 24.0) / cols as f32).max(16.0);
    let cell_h = ((logical.1 - 24.0) / rows as f32).max(16.0);
    for i in 0..count {
        let c = i % cols;
        let r = i / cols;
        let w = (cell_w - 6.0).max(12.0);
        let h = (cell_h - 6.0).max(12.0);
        scene.shape(
            u64::from(i + 2),
            &ShapeSpec {
                rect: Rect::new(12.0 + c as f32 * cell_w, 12.0 + r as f32 * cell_h, w, h),
                kind: ShapeKind::Rounded(12.0),
                material: Material::regular(),
                level: u8::from(full_panel),
                interactive: true,
                lens: false,
                spring: None,
                fallback: Color::hex(0x2A2D2B).with_alpha(0.95),
            },
        );
    }
    scene.end_frame();
}

fn render_one_frame(
    g: &ouro_render::looks::Gpu,
    pipeline: &mut OuroPipeline,
    surface: &SurfaceHandle,
    target_view: &wgpu::TextureView,
    size_px: (u32, u32),
    scale: f32,
) -> (u64, u64) {
    let viewport = Viewport::with_physical_size(
        Size::new(size_px.0, size_px.1),
        iced_core::renderer::Scale {
            window: scale,
            application: 1.0,
        },
    );
    let bounds = Rectangle::new(
        Point::ORIGIN,
        Size::new(size_px.0 as f32 / scale, size_px.1 as f32 / scale),
    );
    let clip = Rectangle::<u32>::with_size(Size::new(size_px.0, size_px.1));
    let prim = GlassPrimitive::new(Arc::clone(surface));

    let t_prep = Instant::now();
    prim.prepare(pipeline, &g.device, &g.queue, &bounds, &viewport);
    let prep_ns = u64::try_from(t_prep.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let mut enc = g
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("slice5-frame"),
        });
    let t_enc = Instant::now();
    prim.render(pipeline, &mut enc, target_view, &clip);
    let enc_ns = u64::try_from(t_enc.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let idx = g.queue.submit(Some(enc.finish()));
    assert!(
        g.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(idx),
                timeout: None,
            })
            .is_ok()
    );
    pipeline.trim();
    (prep_ns, enc_ns)
}

fn allocated_vram_bytes(device: &wgpu::Device) -> u64 {
    device
        .generate_allocator_report()
        .map_or(0, |r| r.total_allocated_bytes)
}

#[test]
fn idle_zero_wakeups_fast_hermetic() {
    let mut scene = GlassScene::new(Appearance::default(), false, false);
    populate_scene(&mut scene, 8, (420.0, 640.0), false);
    // Step once to settle.
    while scene.update(1.0 / 60.0) {}

    // With no animation, backdrop, or config change, `update` must return false (0 frames requested).
    for _ in 0..120 {
        assert!(!scene.update(1.0 / 60.0));
    }
    let before = read_voluntary_ctxt_switches().unwrap_or(0);
    std::thread::sleep(Duration::from_millis(50));
    let after = read_voluntary_ctxt_switches().unwrap_or(0);
    // Only our own sleep causes ~1 context switch; ouro-render spawns zero background threads.
    assert!(
        after.saturating_sub(before) <= 4,
        "unexpected voluntary context switches during idle: before={before} after={after}"
    );
}

#[test]
#[ignore = "60s idle probe (acceptance 10)"]
fn idle_zero_wakeups_60s_probe() {
    let mut scene = GlassScene::new(Appearance::default(), false, false);
    populate_scene(&mut scene, 8, (420.0, 640.0), false);
    while scene.update(1.0 / 60.0) {}

    let before = read_voluntary_ctxt_switches().unwrap_or(0);
    let start = Instant::now();
    std::thread::sleep(Duration::from_secs(60));
    let elapsed = start.elapsed();
    let after = read_voluntary_ctxt_switches().unwrap_or(0);
    assert!(!scene.update(1.0 / 60.0));
    let delta = after.saturating_sub(before);
    eprintln!(
        "IDLE_60S_PROBE: elapsed_s={:.2} voluntary_ctxt_switches_delta={delta}",
        elapsed.as_secs_f64()
    );
    assert!(
        delta <= 5,
        "ouro-render caused unexpected wakeups over 60s: delta={delta}"
    );
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090) — acceptance 7 switching soak"]
fn rtx3090_switching_soak_100_toggles() {
    let g = match standalone(
        AdapterSelection::new(AdapterPreference::Discrete),
        wgpu::Features::empty(),
    ) {
        Ok(g) => g,
        Err(err) => panic!("standalone Vulkan device failed: {err}"),
    };

    let size_px = (840_u32, 1280_u32);
    let scale = 2.0_f32;
    let (_target_tex, target_view) = make_target(&g.device, size_px);

    let mut scene = GlassScene::new(Appearance::default(), false, false);
    populate_scene(&mut scene, 8, (420.0, 640.0), false);
    let surface = GlassSurface::new(1, Some(SurfaceRole::Panel), LookId::LiquidGlass, scene);
    surface.set_base_tint(Some(BaseTint {
        rect: Rect::new(0.0, 0.0, 420.0, 640.0),
        radius: 19.0,
        color: Color::hex(0x171918).with_alpha(0.90),
    }));
    publish_gradient_backdrop(&surface, size_px, scale);

    let mut pipeline = OuroPipeline::with_gpu(g.clone(), wgpu::TextureFormat::Rgba8UnormSrgb);
    pipeline.set_lifecycle_policy(LifecyclePolicy::new(Duration::ZERO, true));

    // Warm up once in LiquidGlass then evict to Solid.
    let _ = render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, scale);
    surface.set_look(LookId::Solid);
    let _ = render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, scale);
    assert!(!pipeline.has_surface_gpu_state(1));
    let solid_vram_baseline = allocated_vram_bytes(&g.device);

    let pool = SurfacePool::new(16 * 1024 * 1024, false);

    // Phase A: 10 immediate-eviction toggles (`release_unused_after_s = 0`) proving VRAM
    // returns to solid baseline +/- 64 KiB and glass steady-state stays within +/- 64 KiB.
    let mut recreate_prep_ns = Vec::with_capacity(10);
    let mut glass_vram_first = None;

    for i in 0..10_u32 {
        surface.set_look(LookId::LiquidGlass);
        publish_gradient_backdrop_from_pool(&pool, &surface, size_px, scale);
        let (prep_ns, _) =
            render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, scale);
        recreate_prep_ns.push(prep_ns);
        let glass_vram = allocated_vram_bytes(&g.device);
        let first = *glass_vram_first.get_or_insert(glass_vram);
        let drift = glass_vram.abs_diff(first);
        assert!(
            drift <= 64 * 1024,
            "glass steady-state VRAM drifted by {drift} bytes (> 64 KiB) on toggle {i}"
        );

        surface.set_look(LookId::Solid);
        let _ = render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, scale);
        assert!(!pipeline.has_surface_gpu_state(1));
        let solid_vram = allocated_vram_bytes(&g.device);
        let solid_drift = solid_vram.abs_diff(solid_vram_baseline);
        assert!(
            solid_drift <= 64 * 1024,
            "solid steady-state VRAM drifted by {solid_drift} bytes (> 64 KiB) on toggle {i}"
        );
    }
    let recreate_p95_us = percentile_us(&mut recreate_prep_ns, 95.0);

    // Phase B: 100 toggles with default kept state (`release_unused_after_s = 30`) verifying
    // RSS plateau (<= 1 MiB over last 75%), flat VRAM, and kept switch prepare p95 <= 0.5 ms.
    pipeline.set_lifecycle_policy(LifecyclePolicy::new(Duration::from_secs(30), true));
    surface.set_look(LookId::LiquidGlass);
    publish_gradient_backdrop_from_pool(&pool, &surface, size_px, scale);
    let _ = render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, scale);
    let kept_vram_baseline = allocated_vram_bytes(&g.device);

    let mut kept_prep_ns = Vec::with_capacity(100);
    let mut rss_samples = Vec::with_capacity(100);
    for i in 0..100_u32 {
        surface.set_look(LookId::Solid);
        let _ = render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, scale);
        assert!(
            pipeline.has_surface_gpu_state(1),
            "state should be kept within 30s"
        );
        surface.set_look(LookId::LiquidGlass);
        let (prep_ns, _) =
            render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, scale);
        kept_prep_ns.push(prep_ns);
        let vram_drift = allocated_vram_bytes(&g.device).abs_diff(kept_vram_baseline);
        assert!(
            vram_drift <= 64 * 1024,
            "kept-state VRAM drifted by {vram_drift} bytes (> 64 KiB) on toggle {i}"
        );
        if let Some(rss) = read_rss_kib() {
            rss_samples.push(rss);
        }
    }
    let kept_p95_us = percentile_us(&mut kept_prep_ns, 95.0);
    let q1_idx = rss_samples.len() / 4;
    let rss_q1 = rss_samples.get(q1_idx).copied().unwrap_or(0);
    let rss_end = rss_samples.last().copied().unwrap_or(0);
    let rss_growth_kib = rss_end.saturating_sub(rss_q1);

    eprintln!(
        "SOAK_100: adapter=\"{}\" recreate_prepare_p95_ms={:.3} kept_prepare_p95_ms={:.3} rss_growth_kib={} evictions={}",
        g.info.name,
        recreate_p95_us / 1_000.0,
        kept_p95_us / 1_000.0,
        rss_growth_kib,
        pipeline.look_evictions()
    );

    assert!(
        rss_growth_kib <= 1024,
        "RSS grew by {rss_growth_kib} KiB over last 75% (> 1024 KiB)"
    );
    assert!(
        kept_p95_us <= 500.0,
        "kept-state switch prepare p95 {:.3} ms exceeded 0.5 ms",
        kept_p95_us / 1_000.0
    );
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090) — acceptance 8 P0 GPU budgets"]
fn rtx3090_p0_gpu_budgets() {
    let g = match standalone(
        AdapterSelection::new(AdapterPreference::Discrete),
        REQUIRED_TIMESTAMP_FEATURES,
    ) {
        Ok(g) => g,
        Err(err) => panic!("standalone Vulkan device with timestamps failed: {err}"),
    };

    type BudgetCase = (&'static str, (u32, u32), f32, u32, bool, f64);
    let scenes: [BudgetCase; 4] = [
        ("bar_3840x76", (3840, 76), 2.0, 6, false, 0.5),
        ("cc_840x1280_b1_default", (840, 1280), 2.0, 8, false, 0.6),
        ("cc_840x1280_full_panel", (840, 1280), 2.0, 8, true, 1.0),
        ("cc_1680x2480_stress", (1680, 2480), 2.0, 8, true, 50.0),
    ];

    for (name, size_px, scale, shapes, full_panel, budget_ms) in scenes {
        let (_target_tex, target_view) = make_target(&g.device, size_px);
        let logical = (size_px.0 as f32 / scale, size_px.1 as f32 / scale);
        let mut scene = GlassScene::new(Appearance::default(), false, false);
        populate_scene(&mut scene, shapes, logical, full_panel);
        let surface = GlassSurface::new(10, Some(SurfaceRole::Panel), LookId::LiquidGlass, scene);
        if !full_panel {
            surface.set_base_tint(Some(BaseTint {
                rect: Rect::new(0.0, 0.0, logical.0, logical.1),
                radius: 19.0,
                color: Color::hex(0x171918).with_alpha(0.90),
            }));
        }
        publish_gradient_backdrop(&surface, size_px, scale);

        let mut pipeline = OuroPipeline::with_gpu(g.clone(), wgpu::TextureFormat::Rgba8UnormSrgb);
        pipeline.set_gpu_timing_mode(GpuTimingMode::Always);
        assert!(pipeline.gpu_timing_supported());

        // Skip 60 warm-up frames, measure frames 61..=160 (P0 window).
        for _ in 0..60 {
            let _ = render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, scale);
            let _ = pipeline.flush_gpu_timing();
        }

        let mut gpu_ns = Vec::with_capacity(100);
        let mut prep_ns = Vec::with_capacity(100);
        let mut enc_ns = Vec::with_capacity(100);
        for _ in 0..100 {
            let (p, e) =
                render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, scale);
            let _ = pipeline.flush_gpu_timing();
            prep_ns.push(p);
            enc_ns.push(e);
            gpu_ns.push(surface.stats().last_gpu_ns());
        }

        let gpu_p50_ms = percentile_us(&mut gpu_ns, 50.0) / 1_000.0;
        let gpu_p95_ms = percentile_us(&mut gpu_ns, 95.0) / 1_000.0;
        let gpu_p99_ms = percentile_us(&mut gpu_ns, 99.0) / 1_000.0;
        let prep_p95_us = percentile_us(&mut prep_ns, 95.0);
        let enc_p95_us = percentile_us(&mut enc_ns, 95.0);

        eprintln!(
            "P0_BUDGET: scene={name} size={}x{} gpu_p50_ms={gpu_p50_ms:.3} gpu_p95_ms={gpu_p95_ms:.3} gpu_p99_ms={gpu_p99_ms:.3} budget_ms={budget_ms:.2} prep_p95_us={prep_p95_us:.1} enc_p95_us={enc_p95_us:.1} samples={}",
            size_px.0,
            size_px.1,
            pipeline.gpu_timing_samples()
        );

        assert!(pipeline.gpu_timing_samples() >= 100);
        assert!(
            gpu_p95_ms <= budget_ms,
            "scene {name} GPU p95 {gpu_p95_ms:.3} ms exceeded budget {budget_ms:.2} ms"
        );
    }
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090) — acceptance 12 VRAM budget & clean release"]
fn rtx3090_vram_budget_and_release() {
    let g = match standalone(
        AdapterSelection::new(AdapterPreference::Discrete),
        wgpu::Features::empty(),
    ) {
        Ok(g) => g,
        Err(err) => panic!("standalone Vulkan device failed: {err}"),
    };

    for (label, size_px, max_mib) in [
        ("cc_840x1280", (840_u32, 1280_u32), 24_u64),
        ("cc_1680x2480", (1680_u32, 2480_u32), 64_u64),
    ] {
        let (_target_tex, target_view) = make_target(&g.device, size_px);
        let mut pipeline = OuroPipeline::with_gpu(g.clone(), wgpu::TextureFormat::Rgba8UnormSrgb);
        pipeline.set_lifecycle_policy(LifecyclePolicy::new(Duration::ZERO, true));

        let baseline = allocated_vram_bytes(&g.device);

        let mut scene = GlassScene::new(Appearance::default(), false, false);
        populate_scene(
            &mut scene,
            8,
            (size_px.0 as f32 / 2.0, size_px.1 as f32 / 2.0),
            false,
        );
        let surface = GlassSurface::new(20, Some(SurfaceRole::Panel), LookId::LiquidGlass, scene);
        publish_gradient_backdrop(&surface, size_px, 2.0);

        let _ = render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, 2.0);
        let with_glass = allocated_vram_bytes(&g.device);
        let delta_bytes = with_glass.saturating_sub(baseline);

        // Switch to solid and trim -> must release back to solid baseline +/- 64 KiB.
        surface.set_look(LookId::Solid);
        let _ = render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, 2.0);
        assert!(!pipeline.has_surface_gpu_state(20));
        let after_release = allocated_vram_bytes(&g.device);
        let residual = after_release.abs_diff(baseline);

        eprintln!(
            "VRAM_BUDGET: scene={label} delta_mib={:.2} limit_mib={max_mib} residual_kib={:.1}",
            delta_bytes as f64 / (1024.0 * 1024.0),
            residual as f64 / 1024.0
        );

        assert!(
            delta_bytes <= max_mib * 1024 * 1024,
            "{label} VRAM delta {:.2} MiB exceeded {max_mib} MiB",
            delta_bytes as f64 / (1024.0 * 1024.0)
        );
        assert!(
            residual <= 64 * 1024,
            "{label} VRAM residual after release {residual} bytes (> 64 KiB)"
        );
    }
}

#[test]
#[ignore = "requires Vulkan GPU (RTX 3090) — acceptance 16 1..64 shape stress"]
fn rtx3090_stress_1_to_64_shapes() {
    let g = match standalone(
        AdapterSelection::new(AdapterPreference::Discrete),
        REQUIRED_TIMESTAMP_FEATURES,
    ) {
        Ok(g) => g,
        Err(err) => panic!("standalone Vulkan device failed: {err}"),
    };

    let size_px = (840_u32, 1280_u32);
    let (_target_tex, target_view) = make_target(&g.device, size_px);

    for scale in [1.0_f32, 2.0_f32] {
        let logical = (size_px.0 as f32 / scale, size_px.1 as f32 / scale);
        for count in [1_u32, 4, 16, 32, 64] {
            let mut scene = GlassScene::new(Appearance::default(), false, false);
            populate_scene(&mut scene, count, logical, false);
            let surface =
                GlassSurface::new(30, Some(SurfaceRole::Panel), LookId::LiquidGlass, scene);
            publish_gradient_backdrop(&surface, size_px, scale);

            let mut pipeline =
                OuroPipeline::with_gpu(g.clone(), wgpu::TextureFormat::Rgba8UnormSrgb);
            pipeline.set_gpu_timing_mode(GpuTimingMode::Always);

            for _ in 0..20 {
                let _ = render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, scale);
                let _ = pipeline.flush_gpu_timing();
            }

            let mut gpu_ns = Vec::with_capacity(60);
            let mut cpu_ns = Vec::with_capacity(60);
            for _ in 0..60 {
                let (p, e) =
                    render_one_frame(&g, &mut pipeline, &surface, &target_view, size_px, scale);
                let _ = pipeline.flush_gpu_timing();
                cpu_ns.push(p.saturating_add(e));
                gpu_ns.push(surface.stats().last_gpu_ns());
            }

            let vram_mib = allocated_vram_bytes(&g.device) as f64 / (1024.0 * 1024.0);
            eprintln!(
                "STRESS_SHAPES: scale={scale:.0} shapes={count:2} gpu_p50_ms={:.3} gpu_p95_ms={:.3} gpu_p99_ms={:.3} cpu_p95_us={:.1} vram_mib={vram_mib:.2}",
                percentile_us(&mut gpu_ns, 50.0) / 1_000.0,
                percentile_us(&mut gpu_ns, 95.0) / 1_000.0,
                percentile_us(&mut gpu_ns, 99.0) / 1_000.0,
                percentile_us(&mut cpu_ns, 95.0),
            );
        }
    }
}
