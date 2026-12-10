//! CPU-side glass scene graph (`GlassScene`, `ShapeSpec`, `ShapeKind`, `ShapeView`)
//! wrapping `liquid_rust::Scene` (`CORE-001` §"GlassScene").

use iced_core::Point;
use liquid_rust::{
    Appearance, Color, ContainerId, Glass, GlassId, Material, Rect, Scene, Shape, Spring, Vec2,
};

/// Stable caller-assigned identifier for one glass shape inside a [`GlassScene`].
pub type ShapeKey = u64;

/// Number of nesting levels (`z = 0..=3`), each mapped to its own `liquid_rust` container
/// so shapes at different nesting depths never SDF-union together (`CORE-001` §"Layering rule").
pub const MAX_LEVELS: usize = 4;

/// Initial capacity reserved for the shape table inside [`GlassScene::new`].
pub const INITIAL_SHAPE_CAPACITY: usize = 64;

/// Shape corner geometry, 1:1 with `liquid_rust::Shape`.
///
/// ```
/// use ouro_render::ShapeKind;
///
/// let k = ShapeKind::Rounded(19.0);
/// assert_eq!(k, ShapeKind::Rounded(19.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShapeKind {
    /// Fully rounded ends (circle when square).
    Capsule,
    /// Continuous-curvature (squircle) corners with iOS smoothing (`0.6`).
    Rounded(f32),
    /// Quarter-circle corners (CSS `border-radius`).
    Circular(f32),
    /// Figma-style smoothed corners with explicit `radius` and `smoothing` (`0..=1`).
    Smooth {
        /// Corner radius in logical points.
        radius: f32,
        /// Corner smoothing factor in `0..=1`.
        smoothing: f32,
    },
}

impl From<ShapeKind> for Shape {
    fn from(kind: ShapeKind) -> Self {
        match kind {
            ShapeKind::Capsule => Self::Capsule,
            ShapeKind::Rounded(r) => Self::Rounded(r),
            ShapeKind::Circular(r) => Self::Circular(r),
            ShapeKind::Smooth { radius, smoothing } => Self::Smooth { radius, smoothing },
        }
    }
}

impl From<Shape> for ShapeKind {
    fn from(shape: Shape) -> Self {
        match shape {
            Shape::Capsule => Self::Capsule,
            Shape::Rounded(r) => Self::Rounded(r),
            Shape::Circular(r) => Self::Circular(r),
            Shape::Smooth { radius, smoothing } => Self::Smooth { radius, smoothing },
        }
    }
}

/// Complete specification of one glass shape upserted into [`GlassScene`].
///
/// ```
/// use ouro_render::{Color, Material, Rect, ShapeKind, ShapeSpec};
///
/// let spec = ShapeSpec {
///     rect: Rect::new(0.0, 0.0, 200.0, 48.0),
///     kind: ShapeKind::Rounded(19.0),
///     material: Material::regular(),
///     level: 0,
///     interactive: false,
///     lens: false,
///     spring: None,
///     fallback: Color::hex(0x171918).with_alpha(0.9),
/// };
/// assert_eq!(spec.level, 0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeSpec {
    /// Logical frame relative to the surface's `GlassLayer` bounds.
    pub rect: Rect,
    /// Corner shape geometry.
    pub kind: ShapeKind,
    /// Resolved `liquid-rust` material parameters.
    pub material: Material,
    /// Container nesting level (`0..=3`; values above 3 clamp to 3).
    pub level: u8,
    /// Enables pointer press / elastic interaction on this shape.
    pub interactive: bool,
    /// Enables magnifier lens lift while pressed.
    pub lens: bool,
    /// Optional spring override used when animating frame/material updates.
    pub spring: Option<Spring>,
    /// Solid-look fallback colour (`CORE-004` `GlassParams.fallback`).
    pub fallback: Color,
}

/// Read-only snapshot of one active shape yielded by [`GlassScene::shapes`] for non-liquid
/// looks such as `solid`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeView {
    /// Caller-assigned shape key.
    pub key: ShapeKey,
    /// Current (possibly mid-animation) logical frame.
    pub frame: Rect,
    /// Current (possibly mid-morph) superellipse corner `(radius_extent, exponent)`.
    pub corner: (f32, f32),
    /// Target corner shape kind.
    pub kind: ShapeKind,
    /// Stacking order (`0..=3`, matching container nesting level).
    pub z: i32,
    /// Solid-look fallback colour for this shape.
    pub fallback: Color,
}

struct ShapeEntry {
    key: ShapeKey,
    id: GlassId,
    level: u8,
    last_rect: Rect,
    last_kind: ShapeKind,
    last_material: Material,
    fallback: Color,
    seen_generation: u32,
    removing: bool,
}

/// CPU-only glass scene graph owned by [`crate::GlassSurface`] on the app side.
///
/// Survives look switches; tracks up to 4 container nesting levels (`z = 0..=3`) and uses
/// mark-and-sweep (`begin_frame` / `shape` / `end_frame`) to upsert and animate-out shapes.
///
/// ```
/// use ouro_render::{Appearance, Color, GlassScene, Material, Rect, ShapeKind, ShapeSpec};
///
/// let mut scene = GlassScene::new(Appearance::default(), true, false);
/// scene.begin_frame();
/// scene.shape(1, &ShapeSpec {
///     rect: Rect::new(0.0, 0.0, 120.0, 40.0),
///     kind: ShapeKind::Capsule,
///     material: Material::regular(),
///     level: 0,
///     interactive: false,
///     lens: false,
///     spring: None,
///     fallback: Color::WHITE,
/// });
/// scene.end_frame();
/// assert_eq!(scene.shapes().count(), 1);
/// ```
pub struct GlassScene {
    inner: Scene,
    shapes: Vec<ShapeEntry>,
    levels: [Option<ContainerId>; MAX_LEVELS],
    level_spacings: [f32; MAX_LEVELS],
    generation: u32,
}

impl Default for GlassScene {
    fn default() -> Self {
        Self::new(Appearance::default(), true, false)
    }
}

impl GlassScene {
    /// Create a new [`GlassScene`] pre-reserving [`INITIAL_SHAPE_CAPACITY`] (64) shape slots.
    #[must_use]
    pub fn new(appearance: Appearance, physics: bool, glass_on_glass: bool) -> Self {
        let mut inner = Scene::new();
        inner.appearance = appearance;
        inner.physics = physics;
        inner.glass_on_glass = glass_on_glass;
        Self {
            inner,
            shapes: Vec::with_capacity(INITIAL_SHAPE_CAPACITY),
            levels: [None; MAX_LEVELS],
            level_spacings: [0.0; MAX_LEVELS],
            generation: 0,
        }
    }

    #[inline]
    fn clamp_level(level: u8) -> u8 {
        level.min((MAX_LEVELS - 1) as u8)
    }

    fn ensure_level(&mut self, level: u8) -> (u8, ContainerId) {
        let clamped = Self::clamp_level(level);
        let idx = usize::from(clamped);
        if let Some(Some(existing)) = self.levels.get(idx) {
            return (clamped, *existing);
        }
        let spacing = self.level_spacings.get(idx).copied().unwrap_or(0.0);
        let cid = self.inner.add_container(spacing, i32::from(clamped));
        if let Some(slot) = self.levels.get_mut(idx) {
            *slot = Some(cid);
        }
        (clamped, cid)
    }

    fn build_glass(&mut self, spec: &ShapeSpec) -> (u8, Glass) {
        let (clamped, container_id) = self.ensure_level(spec.level);
        let mut glass = Glass::new(spec.rect)
            .shape(Shape::from(spec.kind))
            .material(spec.material)
            .container(container_id)
            .z(i32::from(clamped));
        if spec.interactive {
            glass = glass.interactive();
        }
        if spec.lens {
            glass = glass.lens();
        }
        (clamped, glass)
    }

    fn find_active_id(&self, key: ShapeKey) -> Option<GlassId> {
        self.shapes
            .iter()
            .find(|e| e.key == key && !e.removing)
            .map(|e| e.id)
    }

    fn find_preferred_id(&self, key: ShapeKey) -> Option<GlassId> {
        self.find_active_id(key)
            .or_else(|| self.shapes.iter().find(|e| e.key == key).map(|e| e.id))
    }

    fn key_for_id(&self, id: GlassId) -> Option<ShapeKey> {
        self.shapes.iter().find(|e| e.id == id).map(|e| e.key)
    }

    fn prune_removed(&mut self) {
        self.shapes
            .retain(|entry| self.inner.glass(entry.id).is_some());
    }

    /// Begin a new layout frame for mark-and-sweep (`generation += 1`).
    pub fn begin_frame(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    /// Upsert shape `key` for the current frame.
    ///
    /// Adds a new glass node if `key` is absent, or updates its frame, corner shape,
    /// material, and fallback colour when any of them changed.
    pub fn shape(&mut self, key: ShapeKey, spec: &ShapeSpec) {
        if let Some(entry) = self.shapes.iter_mut().find(|e| e.key == key && !e.removing) {
            entry.seen_generation = self.generation;
            entry.fallback = spec.fallback;
            let id = entry.id;
            if entry.last_rect != spec.rect {
                match spec.spring {
                    Some(spring) => self.inner.set_frame_with(id, spec.rect, spring),
                    None => self.inner.set_frame(id, spec.rect),
                }
                entry.last_rect = spec.rect;
            }
            if entry.last_kind != spec.kind {
                self.inner.set_shape(id, Shape::from(spec.kind));
                entry.last_kind = spec.kind;
            }
            if entry.last_material != spec.material {
                match spec.spring {
                    Some(spring) => self.inner.set_material_with(id, spec.material, spring),
                    None => self.inner.set_material(id, spec.material),
                }
                entry.last_material = spec.material;
            }
            return;
        }

        let (clamped, glass) = self.build_glass(spec);
        let id = self.inner.add(glass);
        self.shapes.push(ShapeEntry {
            key,
            id,
            level: clamped,
            last_rect: spec.rect,
            last_kind: spec.kind,
            last_material: spec.material,
            fallback: spec.fallback,
            seen_generation: self.generation,
            removing: false,
        });
    }

    /// Finish the current layout frame, initiating animated removal for any active shape
    /// not visited since [`Self::begin_frame`], and pruning shapes that finished removing.
    pub fn end_frame(&mut self) {
        let generation = self.generation;
        for entry in &mut self.shapes {
            if !entry.removing && entry.seen_generation != generation {
                self.inner.remove(entry.id);
                entry.removing = true;
            }
        }
        self.prune_removed();
    }

    /// Grow a new shape `key` out of existing shape `from` using `spring`.
    ///
    /// Falls back to a normal [`Self::shape`] insert if `from` is not active.
    pub fn expand_from(&mut self, from: ShapeKey, key: ShapeKey, spec: &ShapeSpec, spring: Spring) {
        let Some(source_id) = self.find_active_id(from) else {
            self.shape(key, spec);
            return;
        };
        let (clamped, glass) = self.build_glass(spec);
        let id = self.inner.expand_from(source_id, glass, spring);
        self.shapes.push(ShapeEntry {
            key,
            id,
            level: clamped,
            last_rect: spec.rect,
            last_kind: spec.kind,
            last_material: spec.material,
            fallback: spec.fallback,
            seen_generation: self.generation,
            removing: false,
        });
    }

    /// Morph existing shape `from` into a new shape `key` using `spring` (removing `from`).
    ///
    /// Falls back to a normal [`Self::shape`] insert if `from` is not active.
    pub fn morph_from(&mut self, from: ShapeKey, key: ShapeKey, spec: &ShapeSpec, spring: Spring) {
        let Some(source_id) = self.find_active_id(from) else {
            self.shape(key, spec);
            return;
        };
        if let Some(source_entry) = self
            .shapes
            .iter_mut()
            .find(|e| e.key == from && !e.removing)
        {
            source_entry.removing = true;
        }
        let (clamped, glass) = self.build_glass(spec);
        let id = self.inner.morph_from(source_id, glass, spring);
        self.shapes.push(ShapeEntry {
            key,
            id,
            level: clamped,
            last_rect: spec.rect,
            last_kind: spec.kind,
            last_material: spec.material,
            fallback: spec.fallback,
            seen_generation: self.generation,
            removing: false,
        });
    }

    /// Collapse shape `key` back into target shape `into` using `spring`.
    pub fn collapse_into(&mut self, key: ShapeKey, into: ShapeKey, spring: Spring) {
        let (Some(id), Some(target_id)) = (self.find_active_id(key), self.find_active_id(into))
        else {
            return;
        };
        self.inner.collapse_into(id, target_id, spring);
        if let Some(entry) = self.shapes.iter_mut().find(|e| e.id == id) {
            entry.removing = true;
        }
    }

    /// Shrink shape `key` into target shape `into` using `spring`.
    pub fn shrink_into(&mut self, key: ShapeKey, into: ShapeKey, spring: Spring) {
        let (Some(id), Some(target_id)) = (self.find_active_id(key), self.find_active_id(into))
        else {
            return;
        };
        self.inner.shrink_into(id, target_id, spring);
        if let Some(entry) = self.shapes.iter_mut().find(|e| e.id == id) {
            entry.removing = true;
        }
    }

    /// Animate shape `key` to `rect` with launch velocity from `spring`.
    pub fn set_frame_launched(&mut self, key: ShapeKey, rect: Rect, spring: Spring) {
        if let Some(entry) = self.shapes.iter_mut().find(|e| e.key == key && !e.removing) {
            self.inner.set_frame_launched(entry.id, rect, spring);
            entry.last_rect = rect;
        }
    }

    /// Jump shape `key` immediately to `rect` without spring animation.
    pub fn place(&mut self, key: ShapeKey, rect: Rect) {
        if let Some(entry) = self.shapes.iter_mut().find(|e| e.key == key && !e.removing) {
            self.inner.place(entry.id, rect);
            entry.last_rect = rect;
        }
    }

    /// Transition shape `key`'s material to `material` using `spring`.
    pub fn set_material_with(&mut self, key: ShapeKey, material: Material, spring: Spring) {
        if let Some(entry) = self.shapes.iter_mut().find(|e| e.key == key && !e.removing) {
            self.inner.set_material_with(entry.id, material, spring);
            entry.last_material = material;
        }
    }

    /// Set the liquid-merge spacing for nesting `level` (`0..=3`, clamped).
    pub fn set_level_spacing(&mut self, level: u8, spacing: f32) {
        let clamped = Self::clamp_level(level);
        let idx = usize::from(clamped);
        if let Some(slot) = self.level_spacings.get_mut(idx) {
            *slot = spacing;
        }
        if let Some(Some(cid)) = self.levels.get(idx) {
            self.inner.set_container_spacing(*cid, spacing);
        }
    }

    /// Update scene-wide appearance and accessibility settings.
    pub fn set_appearance(&mut self, appearance: Appearance) {
        self.inner.appearance = appearance;
    }

    /// Enable or disable spring physics (`false` under reduced motion).
    pub fn set_physics(&mut self, on: bool) {
        self.inner.physics = on;
    }

    /// Enable or disable glass-on-glass refraction (`render.liquid_glass.glass_on_glass`).
    pub fn set_glass_on_glass(&mut self, on: bool) {
        self.inner.glass_on_glass = on;
    }

    /// Set the directional rim light angle in degrees (`render.liquid_glass.light_angle_deg`).
    pub fn set_light_angle(&mut self, degrees: f32) {
        self.inner.set_light_angle(degrees);
    }

    /// Forward a pointer-down event at logical point `p`, returning the hit shape's key if any.
    pub fn pointer_down(&mut self, p: Point) -> Option<ShapeKey> {
        let id = self.inner.pointer_down(Vec2::new(p.x, p.y))?;
        self.key_for_id(id)
    }

    /// Forward a pointer-move event at logical point `p`.
    pub fn pointer_move(&mut self, p: Point) {
        self.inner.pointer_move(Vec2::new(p.x, p.y));
    }

    /// Forward a pointer-up event.
    pub fn pointer_up(&mut self) {
        self.inner.pointer_up();
    }

    /// Hit-test logical point `p` against shapes in the scene.
    #[must_use]
    pub fn hit_test(&self, p: Point) -> Option<ShapeKey> {
        let id = self.inner.hit_test(Vec2::new(p.x, p.y))?;
        self.key_for_id(id)
    }

    /// Current (possibly mid-animation) logical frame of `key`, if still present in the scene.
    #[must_use]
    pub fn current_frame(&self, key: ShapeKey) -> Option<Rect> {
        let id = self.find_preferred_id(key)?;
        self.inner.current_frame(id)
    }

    /// Current (possibly mid-morph) corner `(radius_extent, exponent)` of `key`, if present.
    #[must_use]
    pub fn current_corner(&self, key: ShapeKey) -> Option<(f32, f32)> {
        let id = self.find_preferred_id(key)?;
        self.inner.current_corner(id)
    }

    /// Advance spring animations by `dt` seconds; returns `true` while any animation is active.
    pub fn update(&mut self, dt: f32) -> bool {
        let animating = self.inner.update(dt);
        self.prune_removed();
        animating
    }

    /// Iterate over all live shapes in ascending `z` order (`0..=3`) with zero heap allocations.
    pub fn shapes(&self) -> impl Iterator<Item = ShapeView> + '_ {
        (0..MAX_LEVELS).flat_map(move |lvl| {
            let level_u8 = lvl as u8;
            self.shapes
                .iter()
                .filter(move |entry| entry.level == level_u8)
                .filter_map(|entry| {
                    let frame = self.inner.current_frame(entry.id)?;
                    let corner = self.inner.current_corner(entry.id).unwrap_or((0.0, 2.0));
                    Some(ShapeView {
                        key: entry.key,
                        frame,
                        corner,
                        kind: entry.last_kind,
                        z: i32::from(entry.level),
                        fallback: entry.fallback,
                    })
                })
        })
    }

    /// Mutable escape hatch to the underlying `liquid_rust::Scene` (for `LiquidGlass` and
    /// `tests/coverage.rs`).
    #[must_use]
    pub fn native(&mut self) -> &mut Scene {
        &mut self.inner
    }

    /// Read-only access to the underlying `liquid_rust::Scene`.
    #[must_use]
    pub fn native_ref(&self) -> &Scene {
        &self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(rect: Rect, kind: ShapeKind) -> ShapeSpec {
        ShapeSpec {
            rect,
            kind,
            material: Material::regular(),
            level: 0,
            interactive: false,
            lens: false,
            spring: None,
            fallback: Color::WHITE,
        }
    }

    #[test]
    fn current_frame_and_corner_prefer_readded_active_shape_over_removing_entry() {
        let mut scene = GlassScene::new(Appearance::default(), true, false);
        let old_rect = Rect::new(10.0, 20.0, 100.0, 40.0);
        let new_rect = Rect::new(220.0, 140.0, 260.0, 80.0);

        // Frame 1: insert shape key 1.
        scene.begin_frame();
        scene.shape(1, &spec(old_rect, ShapeKind::Circular(4.0)));
        scene.end_frame();
        let old_corner = scene.current_corner(1);
        assert!(old_corner.is_some());

        // Frame 2: omit key 1 so it enters animated removal (still present in scene).
        scene.begin_frame();
        scene.end_frame();
        assert_eq!(scene.current_frame(1), Some(old_rect));
        assert_eq!(scene.current_corner(1), old_corner);

        // Frame 3: re-add key 1 with a different rect and corner before removal completes.
        scene.begin_frame();
        scene.shape(1, &spec(new_rect, ShapeKind::Rounded(24.0)));
        scene.end_frame();

        assert_eq!(scene.current_frame(1), Some(new_rect));
        let new_corner = scene.current_corner(1);
        assert!(new_corner.is_some());
        assert_ne!(new_corner, old_corner);
    }
}
