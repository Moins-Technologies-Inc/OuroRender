//! Slice 2 unit tests for `GlassScene` mark-and-sweep, nesting levels, and normative
//! `ouro_theme::GlassParams -> liquid_rust::Material` mapping against MoinsTech fixtures.

#![allow(clippy::expect_used, clippy::indexing_slicing)]

#[cfg(feature = "gpu")]
mod gpu_tests {
    use ouro_render::{
        Appearance, Color, GlassScene, Material, Rect, Shadow, ShapeKind, ShapeSpec, Spring,
        color_from_rgba, depth_for_height, material_from_glass, resolve_tone,
        shape_kind_from_radius, shape_spec_from_glass,
    };
    use ouro_theme::{BaseMaterial, DepthRule, GlassRole, Radius, Rgba, ToneRef, moinstech};

    fn settle(scene: &mut GlassScene) {
        for _ in 0..600 {
            if !scene.update(1.0 / 120.0) {
                break;
            }
        }
    }

    #[test]
    fn glass_scene_upsert_and_mark_and_sweep() {
        let mut scene = GlassScene::new(Appearance::default(), true, false);
        let spec_a = ShapeSpec {
            rect: Rect::new(0.0, 0.0, 100.0, 40.0),
            kind: ShapeKind::Rounded(10.0),
            material: Material::regular(),
            level: 0,
            interactive: false,
            lens: false,
            spring: None,
            fallback: Color::hex(0x171918),
        };
        let spec_b = ShapeSpec {
            rect: Rect::new(120.0, 0.0, 80.0, 40.0),
            ..spec_a
        };

        // Frame 1: add A and B.
        scene.begin_frame();
        scene.shape(1, &spec_a);
        scene.shape(2, &spec_b);
        scene.end_frame();
        settle(&mut scene);
        assert_eq!(scene.shapes().count(), 2);

        // Frame 2: upsert A with new rect and fallback; omit B so end_frame sweeps it.
        let spec_a2 = ShapeSpec {
            rect: Rect::new(10.0, 10.0, 110.0, 44.0),
            fallback: Color::hex(0xFFDD00),
            spring: Some(Spring::SNAPPY),
            ..spec_a
        };
        scene.begin_frame();
        scene.shape(1, &spec_a2);
        scene.end_frame();
        settle(&mut scene);

        let remaining: Vec<_> = scene.shapes().collect();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].key, 1);
        assert_eq!(remaining[0].fallback, Color::hex(0xFFDD00));
        let frame = scene.current_frame(1).expect("shape 1 present");
        assert!((frame.x - 10.0).abs() < 0.01);
        assert!((frame.width - 110.0).abs() < 0.01);
        assert!(scene.current_frame(2).is_none());
    }

    #[test]
    fn glass_scene_levels_map_to_distinct_z_and_clamp_above_three() {
        let mut scene = GlassScene::new(Appearance::default(), false, true);
        let make = |level: u8| ShapeSpec {
            rect: Rect::new(0.0, 0.0, 50.0, 50.0),
            kind: ShapeKind::Rounded(8.0),
            material: Material::regular(),
            level,
            interactive: false,
            lens: false,
            spring: None,
            fallback: Color::WHITE,
        };

        scene.begin_frame();
        // Insert out of z order, including level 9 which must clamp to level 3.
        scene.shape(30, &make(9));
        scene.shape(10, &make(1));
        scene.shape(20, &make(2));
        scene.shape(0, &make(0));
        scene.end_frame();

        let views: Vec<_> = scene.shapes().collect();
        let keys_and_z: Vec<_> = views.iter().map(|v| (v.key, v.z)).collect();
        assert_eq!(keys_and_z, vec![(0, 0), (10, 1), (20, 2), (30, 3)]);
    }

    #[test]
    fn material_mapping_moinstech_bar_and_pill_fixtures() {
        let theme = moinstech();
        let bar = theme.glass.get(GlassRole::Bar);
        let pill = theme.glass.get(GlassRole::Pill);

        // Bar depth rule: Divide { by: 3.0, min: 4.0, max: 14.0 }.
        let bar_mid = material_from_glass(bar, 36.0);
        assert_eq!(bar_mid.depth, 12.0);
        assert_eq!(material_from_glass(bar, 9.0).depth, 4.0);
        assert_eq!(material_from_glass(bar, 60.0).depth, 14.0);
        assert!((bar_mid.refraction - 0.35).abs() < 1e-6);
        assert!((bar_mid.dispersion - 0.04).abs() < 1e-6);
        assert!((bar_mid.frost - 10.0).abs() < 1e-6);
        assert!((bar_mid.specular - 0.18).abs() < 1e-6);
        assert!((bar_mid.rim - 0.08).abs() < 1e-6);
        assert_eq!(bar_mid.rim_shade, 0.0);
        assert!((bar_mid.edge - 0.08).abs() < 1e-6);
        assert_eq!(
            bar_mid.shadow,
            Shadow {
                offset_y: 0.0,
                blur: 0.0,
                opacity: 0.0,
            }
        );
        assert!(!bar_mid.adaptive);
        assert_eq!(bar_mid.light_tone, Material::regular().dark_tone);
        assert_eq!(bar_mid.dark_tone, Material::regular().dark_tone);
        assert_eq!(bar_mid.tint, bar.tint.map(color_from_rgba));

        // Pill depth rule: Divide { by: 4.0, min: 3.0, max: 8.0 }, capsule radius.
        let pill_mid = material_from_glass(pill, 28.0);
        assert_eq!(pill_mid.depth, 7.0);
        assert_eq!(material_from_glass(pill, 8.0).depth, 3.0);
        assert_eq!(material_from_glass(pill, 48.0).depth, 8.0);
        assert!((pill_mid.refraction - 0.2).abs() < 1e-6);
        assert!((pill_mid.frost - 8.0).abs() < 1e-6);
        assert_eq!(pill_mid.dispersion, 0.0);
        assert_eq!(
            pill_mid.shadow,
            Shadow {
                offset_y: 0.0,
                blur: 0.0,
                opacity: 0.0,
            }
        );

        // Radius -> ShapeKind and fallback -> ShapeSpec.fallback.
        assert_eq!(shape_kind_from_radius(bar.radius), ShapeKind::Rounded(19.0));
        assert_eq!(shape_kind_from_radius(pill.radius), ShapeKind::Capsule);
        assert_eq!(
            shape_kind_from_radius(Radius::Px(16.0)),
            ShapeKind::Rounded(16.0)
        );

        let bar_spec = shape_spec_from_glass(bar, Rect::new(0.0, 0.0, 1920.0, 38.0), 0);
        assert_eq!(bar_spec.kind, ShapeKind::Rounded(19.0));
        assert_eq!(
            bar_spec.fallback,
            color_from_rgba(Rgba::new(23, 25, 24, 230))
        );
        assert_eq!(
            bar_spec.material.depth,
            (38.0_f32 / 3.0_f32).clamp(4.0, 14.0)
        );

        let pill_spec = shape_spec_from_glass(pill, Rect::new(10.0, 5.0, 80.0, 28.0), 1);
        assert_eq!(pill_spec.kind, ShapeKind::Capsule);
        assert_eq!(pill_spec.fallback, color_from_rgba(pill.fallback));
        assert_eq!(pill_spec.level, 1);
    }

    #[test]
    fn depth_rule_and_tone_ref_helpers() {
        assert_eq!(depth_for_height(DepthRule::Fixed(18.0), 500.0), 18.0);
        assert_eq!(
            depth_for_height(
                DepthRule::Divide {
                    by: 3.0,
                    min: 4.0,
                    max: 14.0
                },
                30.0
            ),
            10.0
        );
        assert_eq!(
            resolve_tone(ToneRef::BaseLight, BaseMaterial::Regular),
            Material::regular().light_tone
        );
        assert_eq!(
            resolve_tone(ToneRef::BaseDark, BaseMaterial::Regular),
            Material::regular().dark_tone
        );
        assert_eq!(
            resolve_tone(ToneRef::BaseLight, BaseMaterial::Clear),
            Material::clear().light_tone
        );
        assert_eq!(
            resolve_tone(ToneRef::BaseDark, BaseMaterial::ClearBar),
            Material::clear_bar().dark_tone
        );
        assert_eq!(
            resolve_tone(ToneRef::BaseLight, BaseMaterial::Identity),
            Material::identity().light_tone
        );
    }
}
