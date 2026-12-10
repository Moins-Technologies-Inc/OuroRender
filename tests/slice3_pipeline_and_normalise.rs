//! Hermetic CPU unit tests for `CORE-001` Slice 3:
//! - `GlassSurface::try_scene()` poison handling (Slice 2 N6)
//! - `SurfaceRegistry` lookup, capacity, epoch/duplicate-primitive rule, dead-`Weak` release in `trim`
//! - 0x0 size / invalid scale / zero bounds skip logic
//! - Normalise WGSL shader source, UV transform math (0/90/180/270 + `flip_y`), uniform byte layout
//! - `PixelFormat` -> raw `wgpu::TextureFormat` mapping
//! - `BaseTint` dirty-flag re-normalise trigger
//! - `GlassPrimitive` manual `Debug` formatting
//! - `standalone` `AdapterSelection` and sRGB format helpers

#![cfg(feature = "gpu")]

use std::sync::Arc;
use std::thread;

use iced_core::{Point, Rectangle, Size};
use ouro_capture::{PixelFormat, Transform};
use ouro_render::error::RenderErrorKind;
use ouro_render::looks::{GpuLookState, LookId};
use ouro_render::normalise::{
    NORMALISE_WGSL, NormaliseUniforms, UNIFORM_BYTE_SIZE, apply_uv_transform, needs_renormalise,
    normalise_uv_transform, raw_texture_format,
};
use ouro_render::pipeline::{
    GlassPrimitive, INITIAL_SURFACE_CAPACITY, SurfaceRegistry, is_drawable_size,
};
use ouro_render::{Appearance, BaseTint, Color, GlassScene, GlassSurface, Rect};
use ouro_theme::SurfaceRole;

fn make_surface(key: u64, role: Option<SurfaceRole>) -> Arc<GlassSurface> {
    GlassSurface::new(
        key,
        role,
        LookId::LiquidGlass,
        GlassScene::new(Appearance::default(), true, false),
    )
}

#[test]
fn try_scene_returns_ok_normally_and_poisoned_error_after_panic() {
    let surface = make_surface(1, Some(SurfaceRole::Panel));
    assert!(surface.try_scene().is_ok());

    let handle = Arc::clone(&surface);
    let joined = thread::spawn(move || {
        let _guard = handle.scene();
        #[allow(clippy::panic)]
        {
            panic!("intentional scene poison");
        }
    })
    .join();
    assert!(joined.is_err());

    let res = surface.try_scene();
    assert!(res.is_err());
    if let Err(err) = res {
        assert_eq!(err.kind(), RenderErrorKind::Poisoned);
    }
}

#[test]
fn surface_registry_preallocates_lookup_and_trims_dead_weak() {
    let mut reg: SurfaceRegistry<u32> = SurfaceRegistry::new();
    assert!(reg.capacity() >= INITIAL_SURFACE_CAPACITY);
    assert_eq!(INITIAL_SURFACE_CAPACITY, 16);
    assert_eq!(reg.len(), 0);

    let s1 = make_surface(10, Some(SurfaceRole::Bar));
    let s2 = make_surface(20, Some(SurfaceRole::Panel));

    {
        let (_, entry1) = reg.get_or_insert(&s1, || 100);
        assert_eq!(*entry1, 100);
        *entry1 = 101;
    }
    {
        let (_, entry2) = reg.get_or_insert(&s2, || 200);
        assert_eq!(*entry2, 200);
    }
    assert_eq!(reg.len(), 2);
    assert_eq!(reg.get(10).copied(), Some(101));
    assert_eq!(reg.get(20).copied(), Some(200));
    assert_eq!(reg.get(99), None);

    // Drop s1 and trim: s1's dead Weak must be released, s2 retained.
    drop(s1);
    let removed = reg.trim();
    assert_eq!(removed, 1);
    assert_eq!(reg.len(), 1);
    assert_eq!(reg.get(10), None);
    assert_eq!(reg.get(20).copied(), Some(200));
}

#[test]
fn surface_registry_epoch_rejects_duplicate_primitive_and_warns_once() {
    let mut reg: SurfaceRegistry<u32> = SurfaceRegistry::new();
    let s1 = make_surface(7, Some(SurfaceRole::Panel));
    let s2 = make_surface(8, Some(SurfaceRole::Bar));

    assert_eq!(reg.duplicate_primitives(), 0);
    assert!(!reg.duplicate_warned());

    // First prepare in epoch 1 succeeds.
    assert!(reg.begin_prepare(&s1, || 1).is_some());
    // Second prepare for same surface in same epoch is rejected.
    assert!(reg.begin_prepare(&s1, || 1).is_none());
    assert_eq!(reg.duplicate_primitives(), 1);
    assert!(reg.duplicate_warned());

    // Third prepare increments counter again.
    assert!(reg.begin_prepare(&s1, || 1).is_none());
    assert_eq!(reg.duplicate_primitives(), 2);

    // Different surface in same epoch still succeeds.
    assert!(reg.begin_prepare(&s2, || 2).is_some());

    // After trim() advances epoch, s1 is accepted again.
    let _ = reg.trim();
    assert!(reg.begin_prepare(&s1, || 1).is_some());
    assert_eq!(reg.duplicate_primitives(), 2);
}

#[test]
fn drawable_size_skips_zero_dimensions_and_invalid_scale() {
    let valid_bounds = Rectangle::new(Point::ORIGIN, Size::new(400.0, 300.0));
    assert!(is_drawable_size((800, 600), valid_bounds, 2.0));

    // 0x0 or either physical dimension 0 -> skip.
    assert!(!is_drawable_size((0, 0), valid_bounds, 2.0));
    assert!(!is_drawable_size((0, 600), valid_bounds, 2.0));
    assert!(!is_drawable_size((800, 0), valid_bounds, 2.0));

    // Zero or negative logical bounds -> skip.
    assert!(!is_drawable_size(
        (800, 600),
        Rectangle::new(Point::ORIGIN, Size::new(0.0, 300.0)),
        2.0
    ));
    assert!(!is_drawable_size(
        (800, 600),
        Rectangle::new(Point::ORIGIN, Size::new(400.0, 0.0)),
        2.0
    ));

    // Non-positive or non-finite scale -> skip.
    assert!(!is_drawable_size((800, 600), valid_bounds, 0.0));
    assert!(!is_drawable_size((800, 600), valid_bounds, -1.0));
    assert!(!is_drawable_size((800, 600), valid_bounds, f32::NAN));
    assert!(!is_drawable_size((800, 600), valid_bounds, f32::INFINITY));
}

#[test]
fn normalise_uv_transform_covers_all_rotations_and_flip_y() {
    let (du, dv) = (0.2_f32, 0.1_f32);

    let cases = [
        (
            Transform {
                rotate_deg: 0,
                flip_y: false,
            },
            (0.2, 0.1),
        ),
        (
            Transform {
                rotate_deg: 90,
                flip_y: false,
            },
            (0.9, 0.2),
        ),
        (
            Transform {
                rotate_deg: 180,
                flip_y: false,
            },
            (0.8, 0.9),
        ),
        (
            Transform {
                rotate_deg: 270,
                flip_y: false,
            },
            (0.1, 0.8),
        ),
        (
            Transform {
                rotate_deg: 0,
                flip_y: true,
            },
            (0.2, 0.9),
        ),
        (
            Transform {
                rotate_deg: 90,
                flip_y: true,
            },
            (0.9, 0.8),
        ),
        (
            Transform {
                rotate_deg: 180,
                flip_y: true,
            },
            (0.8, 0.1),
        ),
        (
            Transform {
                rotate_deg: 270,
                flip_y: true,
            },
            (0.1, 0.2),
        ),
    ];

    for (transform, (exp_u, exp_v)) in cases {
        let uv_t = normalise_uv_transform(transform);
        let (su, sv) = apply_uv_transform(uv_t, du, dv);
        assert!(
            (su - exp_u).abs() < 1e-5 && (sv - exp_v).abs() < 1e-5,
            "transform {transform:?}: got ({su}, {sv}), expected ({exp_u}, {exp_v})"
        );
    }
}

#[test]
fn normalise_uniforms_layout_and_wgsl_source() {
    assert_eq!(UNIFORM_BYTE_SIZE, 80);
    let tint = BaseTint {
        rect: Rect::new(10.0, 20.0, 420.0, 640.0),
        radius: 19.0,
        color: Color::hex(0x171918).with_alpha(0.90),
    };
    let uniforms = NormaliseUniforms::new(Transform::IDENTITY, Some(tint), 2.0);
    let bytes = uniforms.to_bytes();
    assert_eq!(bytes.len(), UNIFORM_BYTE_SIZE);

    let tint_enabled = f32::from_le_bytes([bytes[72], bytes[73], bytes[74], bytes[75]]);
    assert!((tint_enabled - 1.0).abs() < 1e-6);

    let no_tint = NormaliseUniforms::new(Transform::IDENTITY, None, 2.0).to_bytes();
    let tint_disabled = f32::from_le_bytes([no_tint[72], no_tint[73], no_tint[74], no_tint[75]]);
    assert!((tint_disabled - 0.0).abs() < 1e-6);

    assert!(NORMALISE_WGSL.contains("fn vs_full"));
    assert!(NORMALISE_WGSL.contains("fn fs_normalise"));
    assert!(NORMALISE_WGSL.contains("linear_to_srgb"));
    assert!(NORMALISE_WGSL.contains("srgb_to_linear"));
}

#[test]
fn raw_texture_format_maps_all_capture_formats() {
    assert_eq!(
        raw_texture_format(PixelFormat::Bgra8),
        wgpu::TextureFormat::Bgra8UnormSrgb
    );
    assert_eq!(
        raw_texture_format(PixelFormat::Bgrx8),
        wgpu::TextureFormat::Bgra8UnormSrgb
    );
    assert_eq!(
        raw_texture_format(PixelFormat::Rgba8),
        wgpu::TextureFormat::Rgba8UnormSrgb
    );
    assert_eq!(
        raw_texture_format(PixelFormat::Rgbx8),
        wgpu::TextureFormat::Rgba8UnormSrgb
    );
}

#[test]
fn base_tint_dirty_flag_triggers_renormalise_only_on_change() {
    let tint_a = BaseTint {
        rect: Rect::new(0.0, 0.0, 420.0, 640.0),
        radius: 19.0,
        color: Color::hex(0x171918).with_alpha(0.90),
    };
    let tint_b = BaseTint {
        rect: Rect::new(0.0, 0.0, 420.0, 640.0),
        radius: 12.0,
        color: Color::hex(0x171918).with_alpha(0.90),
    };

    assert!(!needs_renormalise(
        false,
        Some((840, 1280)),
        (840, 1280),
        Some(tint_a),
        Some(tint_a),
        2.0,
        2.0
    ));
    assert!(needs_renormalise(
        true,
        Some((840, 1280)),
        (840, 1280),
        Some(tint_a),
        Some(tint_a),
        2.0,
        2.0
    ));
    assert!(needs_renormalise(
        false,
        Some((840, 1280)),
        (840, 1280),
        None,
        Some(tint_a),
        2.0,
        2.0
    ));
    assert!(needs_renormalise(
        false,
        Some((840, 1280)),
        (840, 1280),
        Some(tint_a),
        Some(tint_b),
        2.0,
        2.0
    ));
    assert!(needs_renormalise(
        false,
        Some((840, 1280)),
        (800, 1200),
        Some(tint_a),
        Some(tint_a),
        2.0,
        2.0
    ));
    assert!(needs_renormalise(
        false,
        Some((840, 1280)),
        (840, 1280),
        Some(tint_a),
        Some(tint_a),
        2.0,
        1.5
    ));
    assert!(!needs_renormalise(
        false,
        Some((840, 1280)),
        (840, 1280),
        None,
        None,
        2.0,
        1.5
    ));
}

#[test]
fn glass_primitive_manual_debug_and_gpu_look_state_exists() {
    let surface = make_surface(42, Some(SurfaceRole::Panel));
    let prim = GlassPrimitive::new(Arc::clone(&surface));
    let dbg = format!("{prim:?}");
    assert!(dbg.contains("42"), "debug output missing key: {dbg}");
    assert!(dbg.contains("Panel"), "debug output missing role: {dbg}");
    assert!(
        dbg.contains("LiquidGlass") || dbg.contains("liquid-glass"),
        "debug output missing look: {dbg}"
    );
    assert_eq!(prim.surface().key(), 42);

    fn _assert_state_type(_: Option<GpuLookState>) {}
    _assert_state_type(None);
}

#[cfg(feature = "standalone")]
#[test]
fn standalone_srgb_format_selection_and_validation() {
    use ouro_render::config::AdapterPreference;
    use ouro_render::standalone::{AdapterSelection, ensure_srgb_format, select_srgb_format};

    assert_eq!(
        AdapterSelection::default().preference,
        AdapterPreference::Discrete
    );
    assert_eq!(
        AdapterSelection::from(AdapterPreference::Integrated).preference,
        AdapterPreference::Integrated
    );

    assert_eq!(
        ensure_srgb_format(wgpu::TextureFormat::Rgba8UnormSrgb).ok(),
        Some(wgpu::TextureFormat::Rgba8UnormSrgb)
    );
    assert_eq!(
        ensure_srgb_format(wgpu::TextureFormat::Bgra8UnormSrgb).ok(),
        Some(wgpu::TextureFormat::Bgra8UnormSrgb)
    );
    assert!(ensure_srgb_format(wgpu::TextureFormat::Rgba8Unorm).is_err());

    let picked = select_srgb_format(&[
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    ]);
    assert_eq!(picked.ok(), Some(wgpu::TextureFormat::Bgra8UnormSrgb));

    let none_srgb = select_srgb_format(&[
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
    ]);
    assert!(none_srgb.is_err());
}
