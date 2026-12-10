#![forbid(unsafe_code)]
#![doc(test(attr(forbid(unsafe_code))))]

//! Render adapter contract, switchable looks, `render.*` configuration namespace,
//! GPU-free status/CLI (`CORE-001` Slice 1), CPU-side scene/surface/backdrop/solid
//! contract (`CORE-001` Slice 2), the liquid-glass `iced_wgpu` bridge, normalise pass,
//! and standalone Vulkan device helper (`CORE-001` Slice 3), and GPU error policy,
//! `FrameCheck`, look validation, synthetic-backdrop `prewarm`, and `R75-3` recovery
//! (`CORE-001` Slice 4).
//!
//! With `default-features = false`, this crate compiles without `iced_core`, `iced_wgpu`,
//! `wgpu`, `liquid-rust`, `ouro-capture`, or Wayland dependencies so `ouro-cli` and `ouro-gpu`
//! share the single `render.*` namespace and status/CLI surface.

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("ouro-render targets x86_64-unknown-linux-gnu only");

pub mod cli;
pub mod config;
pub mod env;
pub mod error;
pub mod looks;
pub mod status;

#[cfg(feature = "alloc-tests")]
pub mod alloc_probe;
#[cfg(feature = "gpu")]
pub mod backdrop;
#[cfg(feature = "fault-injection")]
pub mod fault;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub mod lifecycle;
#[cfg(feature = "gpu")]
pub mod liquid;
#[cfg(feature = "gpu")]
pub mod material;
#[cfg(feature = "gpu")]
pub mod normalise;
#[cfg(feature = "gpu")]
pub mod pipeline;
#[cfg(feature = "gpu")]
mod pipeline_state;
#[cfg(feature = "gpu")]
pub mod recovery;
#[cfg(feature = "gpu")]
pub mod registry;
#[cfg(feature = "gpu")]
pub mod scene;
#[cfg(feature = "gpu")]
pub mod solid;
#[cfg(feature = "standalone")]
pub mod standalone;
#[cfg(feature = "gpu")]
pub mod surface;
#[cfg(feature = "gpu")]
pub mod timing;
#[cfg(feature = "gpu")]
pub mod validation;

#[cfg(feature = "gpu")]
pub use backdrop::{BackdropFrame, BackdropSlot};
#[cfg(feature = "gpu")]
pub use liquid::LiquidGlass;
#[cfg(feature = "gpu")]
pub use liquid_rust::{
    Animated, Appearance, Color, IOS_SMOOTHING, Material, Rect, Shadow, Spring, Tone, Vec2,
    smooth_corner,
};
#[cfg(feature = "gpu")]
pub use looks::{FrameInput, Gpu, GpuLook, GpuLookState};
#[cfg(feature = "gpu")]
pub use material::{
    color_from_rgba, depth_for_height, material_from_glass, resolve_tone, shape_kind_from_radius,
    shape_spec_from_glass,
};
#[cfg(feature = "gpu")]
pub use pipeline::{GlassPrimitive, OuroPipeline, SurfaceRegistry};
#[cfg(feature = "gpu")]
pub use scene::{GlassScene, ShapeKey, ShapeKind, ShapeSpec, ShapeView};
#[cfg(feature = "standalone")]
pub use standalone::{AdapterSelection, standalone};
#[cfg(feature = "gpu")]
pub use surface::{
    BaseTint, GlassSurface, PrewarmRequest, PrewarmStatus, SurfaceHandle, SurfaceKey, SurfaceStats,
};

/// Internal re-exports used by [`register_looks!`]; not part of the stable public API.
#[doc(hidden)]
pub mod __private {
    pub use ouro_config;
    pub use serde;
}
