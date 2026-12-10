//! Allocation verification suite for `CORE-001` Slice 5 (acceptance 11, `feature = "alloc-tests"`).
//!
//! - Hermetic CPU tests:
//!   - `solid::draw` hot path: **0 heap allocations per frame** after warm-up.
//!   - `GlassScene` hot path (`begin_frame` / `shape` upsert / `end_frame` / `update` / `hit_test`):
//!     **0 heap allocations per frame** after warm-up.
//! - Opt-in GPU `#[ignore]` tests (require `--features alloc-tests,standalone`):
//!   - `gpu::arm_frame_check` + `FrameCheck::finish` adds **0 extra allocations** beyond bare
//!     `CommandEncoder::finish` on an identical encoder shape.
//!   - Records `liquid-rust =0.2.6` per-frame allocation baseline (`count_total`, `bytes_total`).

use iced_core::renderer::Quad;
use iced_core::{Background, Point, Rectangle, Transformation};
use ouro_render::alloc_probe::measure_allocs;
use ouro_render::solid;
use ouro_render::{Appearance, BaseTint, Color, GlassScene, Material, Rect, ShapeKind, ShapeSpec};

struct CountingRenderer {
    quads: usize,
}

impl iced_core::Renderer for CountingRenderer {
    fn fill_quad(&mut self, _quad: Quad, _background: impl Into<Background>) {
        self.quads = self.quads.saturating_add(1);
    }

    fn start_layer(&mut self, _bounds: Rectangle) {}
    fn end_layer(&mut self) {}
    fn start_transformation(&mut self, _transformation: Transformation) {}
    fn end_transformation(&mut self) {}
    fn allocate_image(
        &self,
        _handle: &iced_core::image::Handle,
        _callback: impl FnOnce(Result<iced_core::image::Allocation, iced_core::image::Error>)
        + Send
        + 'static,
    ) {
    }
    fn hint(&mut self, _scale_factor: iced_core::renderer::Scale) {}
    fn scale(&self) -> Option<iced_core::renderer::Scale> {
        None
    }
    fn settings(&self) -> iced_core::renderer::Settings {
        iced_core::renderer::Settings::default()
    }
    fn reset(&mut self, _new_bounds: Rectangle) {}
}

fn make_spec(i: u32) -> ShapeSpec {
    let col = (i % 4) as f32;
    let row = (i / 4) as f32;
    ShapeSpec {
        rect: Rect::new(16.0 + col * 100.0, 16.0 + row * 80.0, 88.0, 68.0),
        kind: ShapeKind::Rounded(16.0),
        material: Material::regular(),
        level: u8::try_from(i % 2).unwrap_or(0),
        interactive: true,
        lens: false,
        spring: None,
        fallback: Color::hex(0x2A2D2B).with_alpha(0.95),
    }
}

#[test]
fn solid_draw_performs_zero_heap_allocations_per_frame() {
    let mut scene = GlassScene::new(Appearance::default(), false, false);
    scene.begin_frame();
    for i in 0..16_u32 {
        scene.shape(u64::from(i + 1), &make_spec(i));
    }
    scene.end_frame();
    let _ = scene.update(1.0 / 60.0);

    let tint = Some(BaseTint {
        rect: Rect::new(0.0, 0.0, 420.0, 640.0),
        radius: 19.0,
        color: Color::hex(0x171918).with_alpha(0.90),
    });

    let mut renderer = CountingRenderer { quads: 0 };
    // Warm up once.
    solid::draw(&mut renderer, Point::ORIGIN, tint, &scene);
    assert_eq!(renderer.quads, 17);

    // Measure 10 steady-state frames: must perform 0 heap allocations.
    let ((), stats) = measure_allocs(|| {
        for _ in 0..10 {
            solid::draw(&mut renderer, Point::ORIGIN, tint, &scene);
        }
    });
    assert_eq!(renderer.quads, 17 + 170);
    assert_eq!(
        stats.count_total, 0,
        "solid::draw allocated on the steady-state frame path: {stats:?}"
    );
}

#[test]
fn glass_scene_hot_path_performs_zero_heap_allocations_after_warmup() {
    let mut scene = GlassScene::new(Appearance::default(), false, false);
    let specs: [ShapeSpec; 16] = core::array::from_fn(|i| make_spec(u32::try_from(i).unwrap_or(0)));

    // Warm-up frame populates slotmap and shape vector within preallocated capacity (64).
    scene.begin_frame();
    for (idx, spec) in specs.iter().enumerate() {
        scene.shape(u64::try_from(idx + 1).unwrap_or(1), spec);
    }
    scene.end_frame();
    let _ = scene.update(1.0 / 60.0);

    // Steady-state frames: upsert existing shapes, sweep, tick, hit-test, iterate.
    let (hits, stats) = measure_allocs(|| {
        let mut total_hits = 0_usize;
        for _ in 0..10 {
            scene.begin_frame();
            for (idx, spec) in specs.iter().enumerate() {
                scene.shape(u64::try_from(idx + 1).unwrap_or(1), spec);
            }
            scene.end_frame();
            let _ = scene.update(1.0 / 60.0);
            if scene.hit_test(Point::new(40.0, 40.0)).is_some() {
                total_hits += 1;
            }
            for view in scene.shapes() {
                total_hits = total_hits.wrapping_add(usize::from(view.frame.width > 0.0));
            }
        }
        total_hits
    });
    assert!(hits > 0);
    assert_eq!(
        stats.count_total, 0,
        "GlassScene steady-state frame path allocated: {stats:?}"
    );
}

#[cfg(feature = "standalone")]
#[test]
#[ignore = "requires Vulkan GPU (RTX 3090)"]
fn frame_check_finish_adds_zero_allocations_over_bare_finish() {
    use ouro_render::config::AdapterPreference;
    use ouro_render::gpu;
    use ouro_render::standalone::{AdapterSelection, standalone};

    let g = match standalone(
        AdapterSelection::new(AdapterPreference::Discrete),
        wgpu::Features::empty(),
    ) {
        Ok(g) => g,
        Err(err) => panic!("standalone Vulkan device failed: {err}"),
    };

    // Warm up wgpu-core encoder pools on this thread.
    for _ in 0..4 {
        let enc = g
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("alloc-warmup"),
            });
        let _ = enc.finish();
    }

    // Measure bare `CommandEncoder::finish`.
    let bare_enc = g
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("alloc-bare"),
        });
    let (_bare_cmd, bare_stats) = measure_allocs(|| bare_enc.finish());

    // Measure `gpu::arm_frame_check()` + `FrameCheck::finish` on identical encoder shape.
    let checked_enc = g
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("alloc-checked"),
        });
    let (res, checked_stats) = measure_allocs(|| {
        let fc = gpu::arm_frame_check();
        fc.finish(checked_enc)
    });
    assert!(res.is_ok(), "clean FrameCheck::finish must succeed");

    let extra_allocs = checked_stats
        .count_total
        .saturating_sub(bare_stats.count_total);
    eprintln!(
        "ALLOC_FRAME_CHECK: bare_count={} bare_bytes={} checked_count={} checked_bytes={} extra_count={}",
        bare_stats.count_total,
        bare_stats.bytes_total,
        checked_stats.count_total,
        checked_stats.bytes_total,
        extra_allocs
    );
    assert_eq!(
        extra_allocs, 0,
        "FrameCheck::finish must add 0 extra allocations over bare CommandEncoder::finish"
    );
}

#[cfg(feature = "standalone")]
#[test]
#[ignore = "requires Vulkan GPU (RTX 3090)"]
fn liquid_rust_render_allocation_baseline_recorded() {
    use ouro_render::config::AdapterPreference;
    use ouro_render::liquid::LiquidGlass;
    use ouro_render::looks::{FrameInput, GpuLook};
    use ouro_render::standalone::{AdapterSelection, standalone};

    let g = match standalone(
        AdapterSelection::new(AdapterPreference::Discrete),
        wgpu::Features::empty(),
    ) {
        Ok(g) => g,
        Err(err) => panic!("standalone Vulkan device failed: {err}"),
    };

    let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
    let size = (840_u32, 1280_u32);
    let make_tex = |label| {
        let tex = g.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    };
    let (_bg_tex, bg_view) = make_tex("alloc-bg");
    let (_dst_tex, dst_view) = make_tex("alloc-dst");

    let mut scene = GlassScene::new(Appearance::default(), false, false);
    scene.begin_frame();
    for i in 0..8_u32 {
        scene.shape(u64::from(i + 1), &make_spec(i));
    }
    scene.end_frame();

    let mut look = match LiquidGlass::new(&g, fmt) {
        Ok(l) => l,
        Err(err) => panic!("LiquidGlass::new failed: {err}"),
    };

    // Warm up pyramid and internal buffers.
    for i in 0..3_u32 {
        let mut enc = g
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("alloc-liquid-warmup"),
            });
        let input = FrameInput {
            backdrop: &bg_view,
            size_px: size,
            scale: 2.0,
            content_changed: i == 0,
        };
        look.encode(&g, &mut enc, &dst_view, &input, &scene);
        let idx = g.queue.submit(Some(enc.finish()));
        assert!(
            g.device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(idx),
                    timeout: None,
                })
                .is_ok()
        );
    }

    // Measure one steady-state `LiquidGlass::encode` (wrapping `liquid_rust::Renderer::render`).
    let mut enc = g
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("alloc-liquid-measure"),
        });
    let input = FrameInput {
        backdrop: &bg_view,
        size_px: size,
        scale: 2.0,
        content_changed: false,
    };
    let ((), stats) = measure_allocs(|| {
        look.encode(&g, &mut enc, &dst_view, &input, &scene);
    });
    let idx = g.queue.submit(Some(enc.finish()));
    assert!(
        g.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(idx),
                timeout: None,
            })
            .is_ok()
    );

    eprintln!(
        "ALLOC_LIQUID_RUST_0_2_6: count_total={} bytes_total={} count_current={} bytes_current={}",
        stats.count_total, stats.bytes_total, stats.count_current, stats.bytes_current
    );
    // Non-regression upper bound on liquid-rust =0.2.6 cluster() allocations (record exact values).
    assert!(
        stats.count_total <= 512,
        "unexpectedly high liquid-rust per-frame allocation count: {stats:?}"
    );
}
