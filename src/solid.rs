//! Quad-based `solid` fallback look (`CORE-001` §"GlassScene").
//!
//! Emits the surface's [`BaseTint`] quad first (when present), followed by every active shape
//! from [`GlassScene::shapes`] in ascending `z` order via [`iced_core::Renderer::fill_quad`],
//! using each shape's `fallback` colour and [`liquid_rust::smooth_corner`] circular radius
//! approximation. Zero heap allocations per frame.

use iced_core::renderer::Quad;
use iced_core::{Background, Border, Color as IcedColor, Point, Rectangle, Shadow, Size};
use liquid_rust::{Color, IOS_SMOOTHING, Rect, smooth_corner};

use crate::scene::{GlassScene, ShapeKind};
use crate::surface::{BaseTint, GlassSurface};

#[inline]
fn to_iced_color(c: Color) -> IcedColor {
    IcedColor::from_rgba(c.r, c.g, c.b, c.a)
}

#[inline]
fn to_iced_rect(origin: Point, r: Rect) -> Rectangle {
    Rectangle::new(
        Point::new(origin.x + r.x, origin.y + r.y),
        Size::new(r.width.max(0.0), r.height.max(0.0)),
    )
}

/// Compute the circular corner radius approximation used by `solid` for `kind` inside `frame`,
/// delegating squircle smoothing to [`liquid_rust::smooth_corner`].
///
/// ```
/// use ouro_render::solid::corner_radius;
/// use ouro_render::{IOS_SMOOTHING, Rect, ShapeKind, smooth_corner};
///
/// let frame = Rect::new(0.0, 0.0, 120.0, 60.0);
/// assert_eq!(corner_radius(ShapeKind::Capsule, frame), 30.0);
/// let (expected, _) = smooth_corner(16.0, IOS_SMOOTHING, 30.0);
/// assert!((corner_radius(ShapeKind::Rounded(16.0), frame) - expected).abs() < 1e-6);
/// ```
#[must_use]
pub fn corner_radius(kind: ShapeKind, frame: Rect) -> f32 {
    let budget = 0.5 * frame.width.min(frame.height).max(0.0);
    match kind {
        ShapeKind::Capsule => budget,
        ShapeKind::Circular(r) => r.clamp(0.0, budget),
        ShapeKind::Rounded(r) => {
            let (extent, _) = smooth_corner(r, IOS_SMOOTHING, budget);
            extent.clamp(0.0, budget)
        }
        ShapeKind::Smooth { radius, smoothing } => {
            let (extent, _) = smooth_corner(radius, smoothing, budget);
            extent.clamp(0.0, budget)
        }
    }
}

/// Draw the `solid` look into `renderer` at `origin`: first `base_tint` (if `Some`), then
/// every shape in `scene.shapes()` in ascending `z` order using its `fallback` colour.
///
/// Performs zero heap allocations.
pub fn draw<R: iced_core::Renderer>(
    renderer: &mut R,
    origin: Point,
    base_tint: Option<BaseTint>,
    scene: &GlassScene,
) {
    if let Some(tint) = base_tint {
        let budget = 0.5 * tint.rect.width.min(tint.rect.height).max(0.0);
        let radius = tint.radius.clamp(0.0, budget);
        renderer.fill_quad(
            Quad {
                bounds: to_iced_rect(origin, tint.rect),
                border: Border::default().rounded(radius),
                shadow: Shadow::default(),
                snap: true,
            },
            Background::Color(to_iced_color(tint.color)),
        );
    }

    for view in scene.shapes() {
        let budget = 0.5 * view.frame.width.min(view.frame.height).max(0.0);
        // `view.corner.0` already reflects `smooth_corner` (including mid-morph interpolation).
        let radius = if view.corner.0.is_finite() {
            view.corner.0.clamp(0.0, budget)
        } else {
            corner_radius(view.kind, view.frame)
        };
        renderer.fill_quad(
            Quad {
                bounds: to_iced_rect(origin, view.frame),
                border: Border::default().rounded(radius),
                shadow: Shadow::default(),
                snap: true,
            },
            Background::Color(to_iced_color(view.fallback)),
        );
    }
}

/// Convenience wrapper drawing a [`GlassSurface`]'s current `base_tint` and `scene` with
/// [`draw`].
pub fn draw_surface<R: iced_core::Renderer>(
    renderer: &mut R,
    origin: Point,
    surface: &GlassSurface,
) {
    let base_tint = surface.base_tint();
    let scene = surface.scene();
    draw(renderer, origin, base_tint, &scene);
}
