#![forbid(unsafe_code)]
#![doc(test(attr(forbid(unsafe_code))))]

//! Render adapter data-only contract, `render.*` configuration namespace,
//! error types, environment-override detection, and GPU-free status/CLI (`CORE-001` Slice 1).
//!
//! With `default-features = false`, this crate compiles without `iced`, `wgpu`, `liquid-rust`,
//! `ouro-capture`, or Wayland dependencies so `ouro-cli` and `ouro-gpu` share the single
//! `render.*` namespace and status/CLI surface.

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("ouro-render targets x86_64-unknown-linux-gnu only");

pub mod cli;
pub mod config;
pub mod env;
pub mod error;
pub mod looks;
pub mod status;

/// Internal re-exports used by [`register_looks!`]; not part of the stable public API.
#[doc(hidden)]
pub mod __private {
    pub use ouro_config;
    pub use serde;
}

/// Emit `$($item)*` when `ouro-render` is built with feature `schema`, or nothing otherwise.
#[cfg(feature = "schema")]
#[doc(hidden)]
#[macro_export]
macro_rules! __if_schema {
    ($($item:tt)*) => {
        $($item)*
    };
}

/// Emit nothing when `ouro-render` is built without feature `schema`.
#[cfg(not(feature = "schema"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __if_schema {
    ($($item:tt)*) => {};
}
