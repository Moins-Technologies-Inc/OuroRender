//! Standalone Vulkan GPU integration tests for `CORE-001` Slice 3 (`#[ignore]`, opt-in on GPU host).
//!
//! Exercises the real RTX 3090 (or any Vulkan adapter) without touching any live display:
//! - `ouro_render::standalone` Vulkan device acquisition + sRGB format check
//! - Normalise WGSL pass: XRGB alpha forcing (X=0 vs X=255 identical, output alpha == 255)
//! - Normalise WGSL pass: 90/180/270 rotations + `flip_y`
//! - Normalise WGSL pass: `BaseTint` sRGB-encoded blending + re-normalise from kept raw texture
//! - `OuroPipeline` + `GlassPrimitive` + `LiquidGlass`: full prepare -> render -> trim cycle,
//!   damage-on-replace upload, `content_changed` reset, duplicate primitive rejection, and `Weak` trim.

#![cfg(feature = "standalone")]

use std::sync::Arc;

use iced_core::{Point, Rectangle, Size};
use iced_wgpu::graphics::Viewport;
use iced_wgpu::primitive::{Pipeline as _, Primitive as _};
use ouro_capture::{
    Captured, DamageRects, LogicalRect, PhysicalRect, PixelFormat, SurfacePool, Transform,
};
use ouro_render::looks::LookId;
use ouro_render::normalise::{NormalisePass, NormaliseUniforms, raw_texture_format};
use ouro_render::pipeline::{GlassPrimitive, OuroPipeline};
use ouro_render::standalone::{AdapterSelection, ensure_srgb_format, standalone};
use ouro_render::{
    Appearance, BaseTint, Color, GlassScene, GlassSurface, Material, Rect, ShapeKind, ShapeSpec,
};
use ouro_theme::SurfaceRole;

fn readback_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let bytes_per_row_unpadded = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let bytes_per_row = bytes_per_row_unpadded.div_ceil(align) * align;
    let buf_size = u64::from(bytes_per_row) * u64::from(height);

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-readback"),
        size: buf_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("test-readback-enc"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let idx = queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        drop(tx.send(res));
    });
    assert!(
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(idx),
                timeout: None,
            })
            .is_ok()
    );
    assert!(rx.recv().is_ok_and(|r| r.is_ok()), "readback map failed");

    let mapped = match slice.get_mapped_range() {
        Ok(m) => m,
        Err(_) => unreachable!(),
    };
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height as usize {
        let start = row * bytes_per_row as usize;
        let end = start + bytes_per_row_unpadded as usize;
        if let Some(row_slice) = mapped.get(start..end) {
            out.extend_from_slice(row_slice);
        }
    }
    drop(mapped);
    staging.unmap();
    out
}

fn make_captured(
    pool: &SurfacePool,
    width: u32,
    height: u32,
    format: PixelFormat,
    transform: Transform,
    damage: DamageRects,
    fill: impl Fn(u32, u32) -> [u8; 4],
) -> Captured {
    let stride = width * 4;
    let total = (stride * height) as usize;
    let writer = pool.try_acquire_write(total, stride);
    assert!(writer.is_ok(), "pool acquire failed");
    let mut writer = match writer {
        Ok(w) => w,
        Err(_) => unreachable!(),
    };
    let bytes = writer.bytes_mut();
    for y in 0..height {
        for x in 0..width {
            let off = (y * stride + x * 4) as usize;
            let px = fill(x, y);
            if let Some(dst) = bytes.get_mut(off..off + 4) {
                dst.copy_from_slice(&px);
            }
        }
    }
    Captured {
        lease: writer.into_lease(),
        size: (width, height),
        format,
        transform,
        src: PhysicalRect {
            x: 0,
            y: 0,
            w: width,
            h: height,
        },
        damage,
        scale: 1.0,
        logical: LogicalRect {
            x: 0,
            y: 0,
            w: width as i32,
            h: height as i32,
        },
    }
}

#[test]
#[ignore = "requires Vulkan GPU"]
fn gpu_standalone_device_and_srgb_check() {
    let gpu = standalone(AdapterSelection::default(), wgpu::Features::empty());
    assert!(gpu.is_ok(), "standalone device failed: {gpu:?}");
    if let Ok(gpu) = gpu {
        assert_eq!(gpu.info.backend, wgpu::Backend::Vulkan);
        assert!(ensure_srgb_format(wgpu::TextureFormat::Rgba8UnormSrgb).is_ok());
    }
}

#[test]
#[ignore = "requires Vulkan GPU"]
fn gpu_normalise_xrgb_alpha_zero_vs_255_identical() {
    let gpu = standalone(AdapterSelection::default(), wgpu::Features::empty())
        .ok()
        .unwrap_or_else(|| unreachable!());
    let pass = NormalisePass::new(&gpu.device);
    let (w, h) = (16_u32, 16_u32);

    let run = |x_byte: u8| -> Vec<u8> {
        let raw = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("raw-xrgb"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: raw_texture_format(PixelFormat::Bgrx8),
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            // BGRA byte order: B=40, G=120, R=200, X=x_byte
            pixels.extend_from_slice(&[40, 120, 200, x_byte]);
        }
        gpu.queue.write_texture(
            raw.as_image_copy(),
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let dst = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("norm-dst"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let uniform_buf = pass.create_uniform_buffer(&gpu.device);
        let uniforms = NormaliseUniforms::new(Transform::IDENTITY, None, 1.0);
        gpu.queue
            .write_buffer(&uniform_buf, 0, &uniforms.to_bytes());
        let raw_view = raw.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = pass.create_bind_group(&gpu.device, &raw_view, &uniform_buf);
        let dst_view = dst.create_view(&wgpu::TextureViewDescriptor::default());

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        pass.encode(&mut enc, &dst_view, &bg);
        let _ = gpu.queue.submit(Some(enc.finish()));
        readback_rgba8(&gpu.device, &gpu.queue, &dst, w, h)
    };

    let out_0 = run(0);
    let out_255 = run(255);
    assert_eq!(
        out_0, out_255,
        "X=0 and X=255 must produce identical output"
    );
    // Check RGBA values: R=200, G=120, B=40, A=255.
    assert_eq!(out_0.get(0..4), Some(&[200_u8, 120, 40, 255][..]));
}

#[test]
#[ignore = "requires Vulkan GPU"]
fn gpu_normalise_transforms_90_180_270_and_flip_y() {
    let gpu = standalone(AdapterSelection::default(), wgpu::Features::empty())
        .ok()
        .unwrap_or_else(|| unreachable!());
    let pass = NormalisePass::new(&gpu.device);
    let (w, h) = (4_u32, 4_u32);

    // 4 quadrants in RGBA8:
    // TL = Red (255,0,0), TR = Green (0,255,0), BL = Blue (0,0,255), BR = Yellow (255,255,0)
    let red = [255_u8, 0, 0, 255];
    let green = [0_u8, 255, 0, 255];
    let blue = [0_u8, 0, 255, 255];
    let yellow = [255_u8, 255, 0, 255];

    let raw = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("raw-quads"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let c = match (x < 2, y < 2) {
                (true, true) => red,
                (false, true) => green,
                (true, false) => blue,
                (false, false) => yellow,
            };
            pixels.extend_from_slice(&c);
        }
    }
    gpu.queue.write_texture(
        raw.as_image_copy(),
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    let raw_view = raw.create_view(&wgpu::TextureViewDescriptor::default());
    let uniform_buf = pass.create_uniform_buffer(&gpu.device);
    let bg = pass.create_bind_group(&gpu.device, &raw_view, &uniform_buf);
    let dst = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dst-quads"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let dst_view = dst.create_view(&wgpu::TextureViewDescriptor::default());

    // Sample pixel (0, 0) (top-left of destination) after each transform:
    // - 0°: TL = Red
    // - 90° CCW: TR (Green) rotates to TL
    // - 180°: BR (Yellow) rotates to TL
    // - 270° CCW (=90° CW): BL (Blue) rotates to TL
    // - 0° + flip_y: BL (Blue) flips to TL
    let cases = [
        (
            Transform {
                rotate_deg: 0,
                flip_y: false,
            },
            red,
        ),
        (
            Transform {
                rotate_deg: 90,
                flip_y: false,
            },
            green,
        ),
        (
            Transform {
                rotate_deg: 180,
                flip_y: false,
            },
            yellow,
        ),
        (
            Transform {
                rotate_deg: 270,
                flip_y: false,
            },
            blue,
        ),
        (
            Transform {
                rotate_deg: 0,
                flip_y: true,
            },
            blue,
        ),
    ];

    for (transform, expected_tl) in cases {
        let uniforms = NormaliseUniforms::new(transform, None, 1.0);
        gpu.queue
            .write_buffer(&uniform_buf, 0, &uniforms.to_bytes());
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        pass.encode(&mut enc, &dst_view, &bg);
        let _ = gpu.queue.submit(Some(enc.finish()));
        let out = readback_rgba8(&gpu.device, &gpu.queue, &dst, w, h);
        assert_eq!(
            out.get(0..4),
            Some(&expected_tl[..]),
            "transform {transform:?} TL pixel mismatch"
        );
    }
}

#[test]
#[ignore = "requires Vulkan GPU"]
fn gpu_liquid_glass_pipeline_prepare_render_trim_and_damage_on_replace() {
    let gpu = standalone(AdapterSelection::default(), wgpu::Features::empty())
        .ok()
        .unwrap_or_else(|| unreachable!());
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut pipeline = OuroPipeline::with_gpu(gpu.clone(), format);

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
            fallback: Color::hex(0x202224),
        },
    );
    scene.end_frame();

    let surface = GlassSurface::new(100, Some(SurfaceRole::Panel), LookId::LiquidGlass, scene);
    let (w, h) = (128_u32, 128_u32);
    let pool = SurfacePool::new((w * h * 4 * 2) as usize, false);

    // Frame A (full blue) -> publish -> prepare/render/trim.
    let frame_a = make_captured(
        &pool,
        w,
        h,
        PixelFormat::Rgba8,
        Transform::IDENTITY,
        DamageRects::full((w, h)),
        |_, _| [20, 40, 200, 255],
    );
    assert!(surface.backdrop().publish(frame_a).is_ok());

    let prim = GlassPrimitive::new(Arc::clone(&surface));
    let viewport =
        Viewport::with_physical_size(Size::new(w, h), iced_core::renderer::Scale::default());
    let bounds = Rectangle::new(Point::ORIGIN, Size::new(w as f32, h as f32));
    let clip = Rectangle::<u32>::with_size(Size::new(w, h));

    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

    prim.prepare(&mut pipeline, &gpu.device, &gpu.queue, &bounds, &viewport);
    // Duplicate primitive in the same epoch must be skipped.
    prim.prepare(&mut pipeline, &gpu.device, &gpu.queue, &bounds, &viewport);
    assert_eq!(pipeline.duplicate_primitives(), 1);

    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    prim.render(&pipeline, &mut enc, &target_view, &clip);
    // Duplicate primitive render in the same epoch must not encode a second time.
    prim.render(&pipeline, &mut enc, &target_view, &clip);
    let _ = gpu.queue.submit(Some(enc.finish()));
    pipeline.trim();

    let pixels_1 = readback_rgba8(&gpu.device, &gpu.queue, &target, w, h);
    assert_eq!(pixels_1.len(), (w * h * 4) as usize);
    // Pixel outside glass shape (0, 0) should reflect the blue backdrop with alpha 255.
    assert_eq!(pixels_1.get(0..4), Some(&[20_u8, 40, 200, 255][..]));
    assert_eq!(surface.stats().frames(), 1);

    // Damage on replace: publish B (damage r1) then C (damage r2) before next prepare.
    let r1 = PhysicalRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let r2 = PhysicalRect {
        x: 112,
        y: 112,
        w: 16,
        h: 16,
    };
    let frame_b = make_captured(
        &pool,
        w,
        h,
        PixelFormat::Rgba8,
        Transform::IDENTITY,
        DamageRects::from_rect(r1),
        |x, y| {
            if x < 16 && y < 16 {
                [220, 30, 30, 255]
            } else {
                [20, 40, 200, 255]
            }
        },
    );
    let frame_c = make_captured(
        &pool,
        w,
        h,
        PixelFormat::Rgba8,
        Transform::IDENTITY,
        DamageRects::from_rect(r2),
        |x, y| {
            if x < 16 && y < 16 {
                [220, 30, 30, 255]
            } else if x >= 112 && y >= 112 {
                [30, 220, 30, 255]
            } else {
                [20, 40, 200, 255]
            }
        },
    );
    assert!(surface.backdrop().publish(frame_b).is_ok());
    assert!(surface.backdrop().publish(frame_c).is_ok());

    // Also set BaseTint on a subsequent frame to verify re-normalise without new capture.
    prim.prepare(&mut pipeline, &gpu.device, &gpu.queue, &bounds, &viewport);
    let mut enc2 = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    prim.render(&pipeline, &mut enc2, &target_view, &clip);
    let _ = gpu.queue.submit(Some(enc2.finish()));
    pipeline.trim();

    let pixels_2 = readback_rgba8(&gpu.device, &gpu.queue, &target, w, h);
    // Corner (0,0) must have r1's red, corner (127,127) must have r2's green!
    assert_eq!(pixels_2.get(0..4), Some(&[220_u8, 30, 30, 255][..]));
    let br_off = ((127 * w + 127) * 4) as usize;
    assert_eq!(
        pixels_2.get(br_off..br_off + 4),
        Some(&[30_u8, 220, 30, 255][..])
    );

    // Set BaseTint without publishing a new capture -> must re-normalise from kept raw texture!
    surface.set_base_tint(Some(BaseTint {
        rect: Rect::new(0.0, 0.0, w as f32, h as f32),
        radius: 0.0,
        color: Color::hex(0x000000).with_alpha(0.5),
    }));
    prim.prepare(&mut pipeline, &gpu.device, &gpu.queue, &bounds, &viewport);
    let mut enc3 = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    prim.render(&pipeline, &mut enc3, &target_view, &clip);
    let _ = gpu.queue.submit(Some(enc3.finish()));
    pipeline.trim();

    let pixels_3 = readback_rgba8(&gpu.device, &gpu.queue, &target, w, h);
    // (0,0) was [220, 30, 30] in sRGB; 50% black tint in sRGB-encoded space -> ~[110, 15, 15, 255].
    let tl = pixels_3.get(0..4).unwrap_or(&[]);
    assert_eq!(tl.len(), 4);
    assert!(
        (i16::from(tl[0]) - 110).abs() <= 2,
        "expected ~110, got {tl:?}"
    );
    assert!(
        (i16::from(tl[1]) - 15).abs() <= 2,
        "expected ~15, got {tl:?}"
    );
    assert!(
        (i16::from(tl[2]) - 15).abs() <= 2,
        "expected ~15, got {tl:?}"
    );
    assert_eq!(tl[3], 255);

    // Drop primitive and surface, then trim -> surface state must be released.
    drop(prim);
    drop(surface);
    pipeline.trim();
    assert_eq!(pipeline.surface_count(), 0);
}
