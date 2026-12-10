//! Normative `ouro_theme::GlassParams -> liquid_rust::Material` mapping (`CORE-001` §"Material mapping",
//! `CORE-004` §"Glass materials").

use liquid_rust::{Color, Material, Rect, Shadow, Tone};
use ouro_theme::{BaseMaterial, DepthRule, GlassParams, Radius, Rgba, ShadowParams, ToneRef};

use crate::scene::{ShapeKind, ShapeSpec};

/// Convert an `ouro_theme::Rgba` (8-bit straight-alpha sRGB) to a `liquid_rust::Color`.
///
/// ```
/// use ouro_render::color_from_rgba;
/// use ouro_theme::Rgba;
///
/// let c = color_from_rgba(Rgba::new(255, 0, 128, 255));
/// assert_eq!(c.r, 1.0);
/// assert_eq!(c.g, 0.0);
/// assert!((c.b - (128.0 / 255.0)).abs() < 1e-6);
/// assert_eq!(c.a, 1.0);
/// ```
#[must_use]
pub fn color_from_rgba(rgba: Rgba) -> Color {
    Color {
        r: f32::from(rgba.r) / 255.0,
        g: f32::from(rgba.g) / 255.0,
        b: f32::from(rgba.b) / 255.0,
        a: f32::from(rgba.a) / 255.0,
    }
}

/// Evaluate a [`DepthRule`] for a shape of `shape_height` logical points using the normative
/// `f32` formula `(shape_height / by).clamp(min, max)`.
///
/// ```
/// use ouro_render::depth_for_height;
/// use ouro_theme::DepthRule;
///
/// let rule = DepthRule::Divide { by: 3.0, min: 4.0, max: 14.0 };
/// assert_eq!(depth_for_height(rule, 36.0), 12.0);
/// assert_eq!(depth_for_height(rule, 9.0), 4.0);
/// assert_eq!(depth_for_height(rule, 60.0), 14.0);
/// assert_eq!(depth_for_height(DepthRule::Fixed(10.0), 60.0), 10.0);
/// ```
#[must_use]
pub fn depth_for_height(rule: DepthRule, shape_height: f32) -> f32 {
    rule.eval(shape_height)
}

/// Return the `liquid_rust::Material` preset corresponding to [`BaseMaterial`].
#[must_use]
pub const fn base_material_preset(base: BaseMaterial) -> Material {
    match base {
        BaseMaterial::Regular => Material::regular(),
        BaseMaterial::Clear => Material::clear(),
        BaseMaterial::ClearBar => Material::clear_bar(),
        BaseMaterial::Identity => Material::identity(),
    }
}

/// Convert an `ouro_theme::Tone` directly to `liquid_rust::Tone`.
///
/// ```
/// use ouro_render::material::tone_from_theme;
/// use ouro_render::Tone;
///
/// assert_eq!(tone_from_theme(ouro_theme::Tone::NONE), Tone::NONE);
/// ```
#[must_use]
pub const fn tone_from_theme(t: ouro_theme::Tone) -> Tone {
    Tone {
        lift: t.lift,
        luminance: t.luminance,
        luminance_mix: t.luminance_mix,
        lighten: t.lighten,
        darken_to: t.darken_to,
        darken: t.darken,
    }
}

/// Resolve an `ouro_theme::ToneRef` against a [`BaseMaterial`] preset's light or dark tone.
///
/// ```
/// use ouro_render::{Material, resolve_tone};
/// use ouro_theme::{BaseMaterial, ToneRef};
///
/// assert_eq!(
///     resolve_tone(ToneRef::BaseDark, BaseMaterial::Regular),
///     Material::regular().dark_tone
/// );
/// ```
#[must_use]
pub const fn resolve_tone(tone_ref: ToneRef, base: BaseMaterial) -> Tone {
    let preset = base_material_preset(base);
    match tone_ref {
        ToneRef::BaseLight => preset.light_tone,
        ToneRef::BaseDark => preset.dark_tone,
        ToneRef::Explicit(t) => tone_from_theme(t),
    }
}

/// Convert an optional `ouro_theme::ShadowParams` to `liquid_rust::Shadow` (`None` -> all zero).
///
/// ```
/// use ouro_render::material::shadow_from_theme;
/// use ouro_render::Shadow;
///
/// assert_eq!(
///     shadow_from_theme(None),
///     Shadow { offset_y: 0.0, blur: 0.0, opacity: 0.0 }
/// );
/// ```
#[must_use]
pub const fn shadow_from_theme(shadow: Option<ShadowParams>) -> Shadow {
    match shadow {
        Some(s) => Shadow {
            offset_y: s.offset_y,
            blur: s.blur,
            opacity: s.opacity,
        },
        None => Shadow {
            offset_y: 0.0,
            blur: 0.0,
            opacity: 0.0,
        },
    }
}

/// Map an `ouro_theme::Radius` token to [`ShapeKind`] (`Capsule` -> `Capsule`, `Px(r)` -> `Rounded(r)`).
///
/// ```
/// use ouro_render::{ShapeKind, shape_kind_from_radius};
/// use ouro_theme::Radius;
///
/// assert_eq!(shape_kind_from_radius(Radius::Capsule), ShapeKind::Capsule);
/// assert_eq!(shape_kind_from_radius(Radius::Px(19.0)), ShapeKind::Rounded(19.0));
/// ```
#[must_use]
pub const fn shape_kind_from_radius(radius: Radius) -> ShapeKind {
    match radius {
        Radius::Capsule => ShapeKind::Capsule,
        Radius::Px(r) => ShapeKind::Rounded(r),
    }
}

/// Map a resolved `ouro_theme::GlassParams` to a `liquid_rust::Material` for a shape of height
/// `shape_height` logical points (`CORE-004` §"Glass materials").
///
/// ```
/// use ouro_render::material_from_glass;
/// use ouro_theme::{GlassRole, moinstech};
///
/// let theme = moinstech();
/// let mat = material_from_glass(theme.glass.get(GlassRole::Bar), 36.0);
/// assert_eq!(mat.depth, 12.0);
/// assert!((mat.refraction - 0.35).abs() < 1e-6);
/// ```
#[must_use]
pub fn material_from_glass(params: &GlassParams, shape_height: f32) -> Material {
    let mut mat = base_material_preset(params.base);
    mat.refraction = params.refraction;
    mat.depth = depth_for_height(params.depth, shape_height);
    mat.dispersion = params.dispersion;
    mat.frost = params.frost;
    mat.splay = params.splay;
    mat.specular = params.specular;
    mat.rim = params.rim;
    mat.rim_shade = params.rim_shade;
    mat.hairline = params.hairline;
    mat.edge = params.edge;
    mat.shadow = shadow_from_theme(Some(params.shadow));
    mat.light_tone = tone_from_theme(params.light_tone);
    mat.dark_tone = tone_from_theme(params.dark_tone);
    mat.adaptive = params.adaptive;
    mat.tint = params.tint.map(color_from_rgba);
    mat.dim = params.dim;
    mat
}

/// Build a [`ShapeSpec`] from resolved [`GlassParams`], logical `rect`, and nesting `level`.
///
/// ```
/// use ouro_render::{Rect, ShapeKind, shape_spec_from_glass};
/// use ouro_theme::{GlassRole, moinstech};
///
/// let theme = moinstech();
/// let spec = shape_spec_from_glass(
///     theme.glass.get(GlassRole::Pill),
///     Rect::new(0.0, 0.0, 80.0, 28.0),
///     1,
/// );
/// assert_eq!(spec.kind, ShapeKind::Capsule);
/// assert_eq!(spec.material.depth, 7.0);
/// ```
#[must_use]
pub fn shape_spec_from_glass(params: &GlassParams, rect: Rect, level: u8) -> ShapeSpec {
    ShapeSpec {
        rect,
        kind: shape_kind_from_radius(params.radius),
        material: material_from_glass(params, rect.height),
        level,
        interactive: false,
        lens: false,
        spring: None,
        fallback: color_from_rgba(params.fallback),
    }
}
