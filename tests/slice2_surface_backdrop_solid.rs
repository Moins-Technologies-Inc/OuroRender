//! Slice 2 unit tests for `BackdropSlot`, `GlassSurface` (`effective_look` / `prewarm_status`
//! state machines), and `solid::draw` draw-list ordering and radius approximation.

#![allow(clippy::expect_used, clippy::indexing_slicing)]

#[cfg(feature = "gpu")]
mod gpu_tests {
    use iced_core::renderer::Quad;
    use iced_core::{Background, Color as IcedColor, Point, Rectangle, Size, Transformation};
    use ouro_capture::{
        Captured, DamageRects, LogicalRect, PhysicalRect, PixelFormat, SurfacePool, Transform,
    };
    use ouro_render::error::RenderErrorKind;
    use ouro_render::looks::LookId;
    use ouro_render::solid;
    use ouro_render::{
        Appearance, BackdropSlot, BaseTint, Color, GlassScene, GlassSurface, IOS_SMOOTHING,
        Material, PrewarmStatus, Rect, ShapeKind, ShapeSpec, smooth_corner,
    };
    use ouro_theme::SurfaceRole;

    fn make_frame(
        pool: &SurfacePool,
        size: (u32, u32),
        format: PixelFormat,
        src: PhysicalRect,
        damage: DamageRects,
    ) -> Captured {
        let byte_len = (size.0 as usize) * (size.1 as usize) * 4;
        let stride = size.0 * 4;
        let writer = pool
            .try_acquire_write(byte_len.max(4), stride)
            .expect("pool slot");
        Captured {
            lease: writer.into_lease(),
            size,
            format,
            transform: Transform::IDENTITY,
            src,
            damage,
            scale: 1.0,
            logical: LogicalRect {
                x: 0,
                y: 0,
                w: size.0 as i32,
                h: size.1 as i32,
            },
        }
    }

    #[test]
    fn backdrop_slot_generation_replacement_drops_lease_and_merges_damage() {
        let pool = SurfacePool::new(1024 * 1024, false);
        let slot = BackdropSlot::new();
        let src = PhysicalRect {
            x: 0,
            y: 0,
            w: 200,
            h: 100,
        };
        let r1 = PhysicalRect {
            x: 0,
            y: 0,
            w: 20,
            h: 20,
        };
        let r2 = PhysicalRect {
            x: 40,
            y: 30,
            w: 25,
            h: 15,
        };
        let r3 = PhysicalRect {
            x: 100,
            y: 50,
            w: 10,
            h: 10,
        };

        assert_eq!(slot.generation(), 0);
        assert!(!slot.has_backdrop());

        // 2-slot pool: publishing 3 frames without consuming proves each replacement drops
        // the previous lease immediately so the pool never returns Busy.
        slot.publish(make_frame(
            &pool,
            (200, 100),
            PixelFormat::Bgra8,
            src,
            DamageRects::from_rect(r1),
        ))
        .expect("publish 1");
        assert_eq!(slot.generation(), 1);
        assert!(slot.has_backdrop());

        slot.publish(make_frame(
            &pool,
            (200, 100),
            PixelFormat::Bgra8,
            src,
            DamageRects::from_rect(r2),
        ))
        .expect("publish 2");
        slot.publish(make_frame(
            &pool,
            (200, 100),
            PixelFormat::Bgra8,
            src,
            DamageRects::from_rect(r3),
        ))
        .expect("publish 3");
        assert_eq!(slot.generation(), 3);

        let (taken, generation) = slot.take_pending().expect("take").expect("pending frame");
        assert_eq!(generation, 3);
        assert_eq!(taken.damage.as_slice(), &[r1, r2, r3]);
        // Even after take_pending, the surface still has a real backdrop until clear().
        assert!(slot.has_backdrop());

        slot.clear();
        assert!(!slot.has_backdrop());
        assert!(!slot.has_pending());
    }

    #[test]
    fn backdrop_slot_damage_cap_16_collapses_to_bounding_box() {
        let pool = SurfacePool::new(1024 * 1024, false);
        let slot = BackdropSlot::new();
        let src = PhysicalRect {
            x: 0,
            y: 0,
            w: 500,
            h: 100,
        };

        for i in 0..17_u32 {
            let rect = PhysicalRect {
                x: i * 20,
                y: 10,
                w: 10,
                h: 15,
            };
            slot.publish(make_frame(
                &pool,
                (500, 100),
                PixelFormat::Bgra8,
                src,
                DamageRects::from_rect(rect),
            ))
            .expect("publish");
        }

        let (taken, _) = slot.take_pending().expect("take").expect("frame");
        assert_eq!(taken.damage.len(), 1);
        assert_eq!(
            taken.damage.as_slice(),
            &[PhysicalRect {
                x: 0,
                y: 10,
                w: 16 * 20 + 10,
                h: 15,
            }]
        );
    }

    #[test]
    fn backdrop_slot_size_format_or_src_change_forces_full_damage() {
        let pool = SurfacePool::new(1024 * 1024, false);
        let small_dmg = DamageRects::from_rect(PhysicalRect {
            x: 2,
            y: 2,
            w: 4,
            h: 4,
        });
        let src1 = PhysicalRect {
            x: 0,
            y: 0,
            w: 100,
            h: 80,
        };

        // Size change -> full upload.
        let slot = BackdropSlot::new();
        slot.publish(make_frame(
            &pool,
            (100, 80),
            PixelFormat::Bgra8,
            src1,
            small_dmg,
        ))
        .expect("p1");
        let src2 = PhysicalRect {
            x: 0,
            y: 0,
            w: 120,
            h: 80,
        };
        slot.publish(make_frame(
            &pool,
            (120, 80),
            PixelFormat::Bgra8,
            src2,
            small_dmg,
        ))
        .expect("p2");
        let (taken, _) = slot.take_pending().expect("take").expect("frame");
        assert_eq!(taken.damage, DamageRects::full((120, 80)));
        drop(taken);

        // Format change -> full upload.
        slot.publish(make_frame(
            &pool,
            (100, 80),
            PixelFormat::Bgra8,
            src1,
            small_dmg,
        ))
        .expect("p3");
        slot.publish(make_frame(
            &pool,
            (100, 80),
            PixelFormat::Rgba8,
            src1,
            small_dmg,
        ))
        .expect("p4");
        let (taken, _) = slot.take_pending().expect("take").expect("frame");
        assert_eq!(taken.damage, DamageRects::full((100, 80)));
        drop(taken);

        // src rect change -> full upload.
        slot.publish(make_frame(
            &pool,
            (100, 80),
            PixelFormat::Bgra8,
            src1,
            small_dmg,
        ))
        .expect("p5");
        let src_shifted = PhysicalRect {
            x: 4,
            y: 4,
            w: 92,
            h: 72,
        };
        slot.publish(make_frame(
            &pool,
            (100, 80),
            PixelFormat::Bgra8,
            src_shifted,
            small_dmg,
        ))
        .expect("p6");
        let (taken, _) = slot.take_pending().expect("take").expect("frame");
        assert_eq!(taken.damage, DamageRects::full((92, 72)));
    }

    #[test]
    fn surface_effective_look_and_prewarm_state_machine() {
        let surface = GlassSurface::new(
            42,
            Some(SurfaceRole::Panel),
            LookId::LiquidGlass,
            GlassScene::new(Appearance::default(), true, false),
        );
        assert_eq!(surface.key(), 42);
        assert_eq!(surface.role(), Some(SurfaceRole::Panel));
        assert_eq!(surface.prewarm_status(), PrewarmStatus::Pending);

        // No backdrop yet -> effective_look is solid.
        assert_eq!(surface.effective_look(), LookId::Solid);

        // Invalid prewarm arguments rejected.
        assert_eq!(
            surface
                .prewarm((0, 100), 1.0)
                .expect_err("zero width")
                .kind(),
            RenderErrorKind::InvalidArgument
        );
        assert_eq!(
            surface
                .prewarm((100, 0), 1.0)
                .expect_err("zero height")
                .kind(),
            RenderErrorKind::InvalidArgument
        );
        assert_eq!(
            surface
                .prewarm((100, 100), 0.0)
                .expect_err("zero scale")
                .kind(),
            RenderErrorKind::InvalidArgument
        );
        assert_eq!(
            surface
                .prewarm((100, 100), -2.0)
                .expect_err("neg scale")
                .kind(),
            RenderErrorKind::InvalidArgument
        );
        assert_eq!(
            surface
                .prewarm((100, 100), f32::NAN)
                .expect_err("nan scale")
                .kind(),
            RenderErrorKind::InvalidArgument
        );

        // Valid prewarm arms GPU look for the prewarm frame even without a real backdrop.
        surface.prewarm((840, 1280), 1.0).expect("valid prewarm");
        assert_eq!(surface.effective_look(), LookId::LiquidGlass);
        assert_eq!(surface.prewarm_status(), PrewarmStatus::Pending);

        // Completing prewarm returns effective_look to solid until a real backdrop arrives.
        surface.complete_prewarm(Ok(()));
        assert_eq!(surface.prewarm_status(), PrewarmStatus::Ready);
        assert_eq!(surface.effective_look(), LookId::Solid);

        // Publishing a real backdrop switches effective_look to LiquidGlass.
        let pool = SurfacePool::new(4096, false);
        let src = PhysicalRect {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
        };
        surface
            .backdrop()
            .publish(make_frame(
                &pool,
                (16, 16),
                PixelFormat::Bgra8,
                src,
                DamageRects::full((16, 16)),
            ))
            .expect("publish");
        assert_eq!(surface.effective_look(), LookId::LiquidGlass);

        // Safe mode forces solid even with backdrop.
        surface.set_safe_mode(true);
        assert_eq!(surface.effective_look(), LookId::Solid);
        surface.set_safe_mode(false);
        assert_eq!(surface.effective_look(), LookId::LiquidGlass);

        // Failed prewarm / failed look forces solid.
        surface.complete_prewarm(Err(RenderErrorKind::GpuValidation));
        assert_eq!(
            surface.prewarm_status(),
            PrewarmStatus::Failed(RenderErrorKind::GpuValidation)
        );
        assert_eq!(surface.effective_look(), LookId::Solid);

        // Switching configured look to Solid rejects prewarm.
        surface.set_look(LookId::Solid);
        assert_eq!(
            surface
                .prewarm((100, 100), 1.0)
                .expect_err("solid prewarm")
                .kind(),
            RenderErrorKind::InvalidArgument
        );
    }

    #[derive(Default)]
    struct RecordingRenderer {
        quads: Vec<(Quad, Background)>,
    }

    impl iced_core::Renderer for RecordingRenderer {
        fn fill_quad(&mut self, quad: Quad, background: impl Into<Background>) {
            self.quads.push((quad, background.into()));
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

    #[test]
    fn solid_draw_emits_base_tint_first_then_shapes_in_z_order() {
        let mut scene = GlassScene::new(Appearance::default(), false, false);
        let base_color = Color::hex(0x171918).with_alpha(0.90);
        let tile_color = Color::hex(0x2A2D2B).with_alpha(1.0);
        let knob_color = Color::hex(0xFAF9F6).with_alpha(1.0);

        scene.begin_frame();
        // Insert level 2 before level 0 to verify z-ordering.
        scene.shape(
            2,
            &ShapeSpec {
                rect: Rect::new(40.0, 40.0, 24.0, 24.0),
                kind: ShapeKind::Capsule,
                material: Material::regular(),
                level: 2,
                interactive: false,
                lens: false,
                spring: None,
                fallback: knob_color,
            },
        );
        scene.shape(
            1,
            &ShapeSpec {
                rect: Rect::new(12.0, 12.0, 120.0, 60.0),
                kind: ShapeKind::Rounded(16.0),
                material: Material::regular(),
                level: 0,
                interactive: false,
                lens: false,
                spring: None,
                fallback: tile_color,
            },
        );
        scene.end_frame();

        let tint = BaseTint {
            rect: Rect::new(0.0, 0.0, 300.0, 200.0),
            radius: 19.0,
            color: base_color,
        };

        let mut renderer = RecordingRenderer::default();
        solid::draw(&mut renderer, Point::new(10.0, 20.0), Some(tint), &scene);

        assert_eq!(renderer.quads.len(), 3);

        // Quad 0: BaseTint.
        let (q0, bg0) = &renderer.quads[0];
        assert_eq!(
            q0.bounds,
            Rectangle::new(Point::new(10.0, 20.0), Size::new(300.0, 200.0))
        );
        assert_eq!(q0.border.radius.top_left, 19.0);
        assert_eq!(
            *bg0,
            Background::Color(IcedColor::from_rgba(
                base_color.r,
                base_color.g,
                base_color.b,
                base_color.a
            ))
        );

        // Quad 1: Level 0 tile (Rounded(16.0) -> smooth_corner extent).
        let (q1, bg1) = &renderer.quads[1];
        assert_eq!(
            q1.bounds,
            Rectangle::new(Point::new(22.0, 32.0), Size::new(120.0, 60.0))
        );
        let (expected_r, _) = smooth_corner(16.0, IOS_SMOOTHING, 30.0);
        assert!((q1.border.radius.top_left - expected_r).abs() < 1e-4);
        assert_eq!(
            *bg1,
            Background::Color(IcedColor::from_rgba(
                tile_color.r,
                tile_color.g,
                tile_color.b,
                tile_color.a
            ))
        );

        // Quad 2: Level 2 knob (Capsule -> half shorter side = 12.0).
        let (q2, bg2) = &renderer.quads[2];
        assert_eq!(
            q2.bounds,
            Rectangle::new(Point::new(50.0, 60.0), Size::new(24.0, 24.0))
        );
        assert!((q2.border.radius.top_left - 12.0).abs() < 1e-4);
        assert_eq!(
            *bg2,
            Background::Color(IcedColor::from_rgba(
                knob_color.r,
                knob_color.g,
                knob_color.b,
                knob_color.a
            ))
        );

        // Without BaseTint, only the 2 shapes are emitted.
        let mut renderer2 = RecordingRenderer::default();
        solid::draw(&mut renderer2, Point::ORIGIN, None, &scene);
        assert_eq!(renderer2.quads.len(), 2);
    }
}
