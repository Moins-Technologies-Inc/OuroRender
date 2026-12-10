//! API coverage test for every CPU row of the `liquid-rust 0.2.6` table in
//! `plans/ouro-core/CORE-001-render-adapter.md` (§"Coverage of liquid-rust 0.2.6 public API").

#![allow(clippy::expect_used, clippy::indexing_slicing)]

#[cfg(feature = "gpu")]
mod gpu_tests {
    use iced_core::Point;
    use ouro_render::{
        Animated, Appearance, Color, GlassScene, IOS_SMOOTHING, Material, Rect, Shadow, ShapeKey,
        ShapeKind, ShapeSpec, Spring, Tone, Vec2, smooth_corner,
    };

    fn base_spec(rect: Rect, level: u8) -> ShapeSpec {
        ShapeSpec {
            rect,
            kind: ShapeKind::Rounded(12.0),
            material: Material::regular(),
            level,
            interactive: false,
            lens: false,
            spring: None,
            fallback: Color::hex(0x171918).with_alpha(0.9),
        }
    }

    fn settle(scene: &mut GlassScene) {
        for _ in 0..600 {
            if !scene.update(1.0 / 120.0) {
                break;
            }
        }
    }

    #[test]
    fn coverage_scene_appearance_physics_and_containers() {
        let appearance = Appearance {
            dark: true,
            transparency: 0.85,
            reduce_transparency: false,
            increase_contrast: true,
            reduce_motion: false,
            adapt_to_content: true,
        };
        let mut scene = GlassScene::new(appearance, true, true);
        assert_eq!(scene.native().appearance, appearance);
        assert!(scene.native().physics);
        assert!(scene.native().glass_on_glass);

        // Mutate appearance, physics, glass_on_glass, light_angle, level spacing.
        let updated = Appearance {
            dark: false,
            reduce_transparency: true,
            reduce_motion: true,
            ..appearance
        };
        scene.set_appearance(updated);
        scene.set_physics(false);
        scene.set_glass_on_glass(false);
        scene.set_light_angle(45.0);
        scene.set_level_spacing(0, 16.0);
        scene.set_level_spacing(1, 8.0);

        assert_eq!(scene.native().appearance, updated);
        assert!(!scene.native().physics);
        assert!(!scene.native().glass_on_glass);

        // Upsert shapes at levels 0 and 1, then verify shapes() and native() reflect them.
        scene.begin_frame();
        scene.shape(1, &base_spec(Rect::new(0.0, 0.0, 200.0, 48.0), 0));
        scene.shape(
            2,
            &ShapeSpec {
                kind: ShapeKind::Capsule,
                interactive: true,
                lens: true,
                ..base_spec(Rect::new(10.0, 6.0, 60.0, 36.0), 1)
            },
        );
        scene.end_frame();
        settle(&mut scene);

        let views: Vec<_> = scene.shapes().collect();
        assert_eq!(views.len(), 2);
        assert_eq!(views[0].key, 1);
        assert_eq!(views[0].z, 0);
        assert_eq!(views[1].key, 2);
        assert_eq!(views[1].z, 1);
    }

    #[test]
    fn coverage_shapes_corners_and_mutations() {
        let mut scene = GlassScene::new(Appearance::default(), true, false);
        scene.begin_frame();
        let k1: ShapeKey = 10;
        let k2: ShapeKey = 11;
        let k3: ShapeKey = 12;
        let k4: ShapeKey = 13;

        scene.shape(
            k1,
            &ShapeSpec {
                kind: ShapeKind::Capsule,
                ..base_spec(Rect::new(0.0, 0.0, 100.0, 40.0), 0)
            },
        );
        scene.shape(
            k2,
            &ShapeSpec {
                kind: ShapeKind::Rounded(12.0),
                ..base_spec(Rect::new(120.0, 0.0, 100.0, 40.0), 0)
            },
        );
        scene.shape(
            k3,
            &ShapeSpec {
                kind: ShapeKind::Circular(10.0),
                ..base_spec(Rect::new(240.0, 0.0, 100.0, 40.0), 0)
            },
        );
        scene.shape(
            k4,
            &ShapeSpec {
                kind: ShapeKind::Smooth {
                    radius: 12.0,
                    smoothing: IOS_SMOOTHING,
                },
                ..base_spec(Rect::new(360.0, 0.0, 100.0, 40.0), 0)
            },
        );
        scene.end_frame();
        settle(&mut scene);

        assert_eq!(
            scene.current_frame(k1),
            Some(Rect::new(0.0, 0.0, 100.0, 40.0))
        );
        let (r_rounded, e_rounded) = scene.current_corner(k2).expect("k2 corner");
        let (r_expected, e_expected) = smooth_corner(12.0, IOS_SMOOTHING, 20.0);
        assert!((r_rounded - r_expected).abs() < 1e-4);
        assert!((e_rounded - e_expected).abs() < 1e-4);

        // place jumps immediately without animation.
        let jumped = Rect::new(50.0, 50.0, 100.0, 40.0);
        scene.place(k1, jumped);
        assert_eq!(scene.current_frame(k1), Some(jumped));

        // set_frame_launched and set_material_with start animations.
        scene.set_frame_launched(k2, Rect::new(120.0, 80.0, 100.0, 40.0), Spring::SNAPPY);
        scene.set_material_with(k3, Material::tinted(Color::BLUE), Spring::SMOOTH);
        assert!(scene.update(1.0 / 120.0));
        settle(&mut scene);
        assert!(!scene.update(1.0 / 120.0));
    }

    #[test]
    fn coverage_transitions_and_pointer_hit_test() {
        let mut scene = GlassScene::new(Appearance::default(), true, false);
        scene.begin_frame();
        let trigger: ShapeKey = 1;
        let mut trigger_spec = base_spec(Rect::new(20.0, 20.0, 80.0, 40.0), 0);
        trigger_spec.interactive = true;
        scene.shape(trigger, &trigger_spec);
        scene.end_frame();
        settle(&mut scene);

        // Pointer hit-test & interaction.
        assert_eq!(scene.hit_test(Point::new(50.0, 40.0)), Some(trigger));
        assert_eq!(scene.hit_test(Point::new(500.0, 500.0)), None);
        assert_eq!(scene.pointer_down(Point::new(50.0, 40.0)), Some(trigger));
        scene.pointer_move(Point::new(55.0, 42.0));
        scene.pointer_up();

        // expand_from -> collapse_into.
        let popup: ShapeKey = 2;
        scene.expand_from(
            trigger,
            popup,
            &base_spec(Rect::new(20.0, 80.0, 200.0, 120.0), 0),
            Spring::EMERGE,
        );
        assert!(scene.current_frame(popup).is_some());
        scene.collapse_into(popup, trigger, Spring::RECEDE);
        settle(&mut scene);
        assert!(scene.current_frame(popup).is_none());

        // morph_from -> shrink_into.
        let morphed: ShapeKey = 3;
        scene.morph_from(
            trigger,
            morphed,
            &base_spec(Rect::new(40.0, 20.0, 140.0, 50.0), 0),
            Spring::SMOOTH,
        );
        assert!(scene.current_frame(morphed).is_some());
        let target: ShapeKey = 4;
        scene.begin_frame();
        scene.shape(morphed, &base_spec(Rect::new(40.0, 20.0, 140.0, 50.0), 0));
        scene.shape(target, &base_spec(Rect::new(300.0, 20.0, 60.0, 40.0), 0));
        scene.end_frame();
        scene.shrink_into(morphed, target, Spring::RECEDE);
        settle(&mut scene);
        assert!(scene.current_frame(morphed).is_none());
    }

    #[test]
    fn coverage_reexported_material_motion_and_geometry_types() {
        // Material presets and builders.
        let _ = Material::regular();
        let _ = Material::clear();
        let _ = Material::clear_bar();
        let _ = Material::identity();
        let tinted = Material::tinted(Color::BLUE).tint(Color::WHITE.with_alpha(0.5));
        assert_eq!(tinted.tint, Some(Color::WHITE.with_alpha(0.5)));

        // Tone, Shadow, Color.
        let _ = Tone::NONE;
        let _ = Shadow {
            offset_y: 0.0,
            blur: 0.0,
            opacity: 0.0,
        };
        let _ = (
            Color::BLUE,
            Color::GREEN,
            Color::RED,
            Color::YELLOW,
            Color::CYAN,
            Color::WHITE,
        );

        // Spring presets and Animated solver.
        let _ = (
            Spring::SMOOTH,
            Spring::SNAPPY,
            Spring::BOUNCY,
            Spring::INTERACTIVE,
            Spring::EMERGE,
            Spring::RECEDE,
            Spring::KNOB_SETTLE,
        );
        let custom = Spring::new(0.3, 0.1);
        let nb = custom.without_bounce();
        assert!(custom.angular_frequency() > 0.0);
        let _ = nb.solve(0.1, 0.0, 1.0);

        let mut anim = Animated::new(0.0, Spring::SNAPPY);
        assert!(anim.is_at_rest());
        anim.animate_to(10.0, Spring::SNAPPY);
        assert!(!anim.is_at_rest());
        anim.step(1.0 / 60.0);
        anim.launch_to(20.0, Spring::BOUNCY, 5.0);
        anim.snap(20.0);
        assert!(anim.is_at_rest());

        // Rect and Vec2.
        let r = Rect::centered(Vec2::new(50.0, 30.0), Vec2::new(100.0, 60.0));
        assert_eq!(r.center(), Vec2::new(50.0, 30.0));
    }
}
