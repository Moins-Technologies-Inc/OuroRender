//! Switchable render look registry (`LookId`, [`API_VERSION`], and [`crate::register_looks!`]).
//!
//! Only the data-only identifier types compile without feature `gpu` (`CORE-001` N-4).

use core::fmt;

/// Semantic version of the `ouro-render` look contract.
///
/// ```
/// use ouro_render::looks::{API_VERSION, ApiVersion};
///
/// assert_eq!(API_VERSION, ApiVersion { major: 1, minor: 0 });
/// assert_eq!(API_VERSION.to_string(), "1.0");
/// ```
#[derive(
    ::core::clone::Clone,
    ::core::marker::Copy,
    ::core::fmt::Debug,
    ::core::cmp::PartialEq,
    ::core::cmp::Eq,
    ::core::hash::Hash,
)]
pub struct ApiVersion {
    /// Breaking contract major version.
    pub major: u16,
    /// Backwards-compatible contract minor version.
    pub minor: u16,
}

impl fmt::Display for ApiVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// Current render adapter API version (`1.0`).
pub const API_VERSION: ApiVersion = ApiVersion { major: 1, minor: 0 };

/// Internal helper macro classifying whether a look registration arm is a GPU look.
#[doc(hidden)]
#[macro_export]
macro_rules! __look_is_gpu {
    (quads($fn_path:path)) => {
        false
    };
    (gpu($ty_path:path)) => {
        true
    };
}

/// Declare a closed enum of render looks with `ALL`, `as_str()`, `from_name()`, `is_gpu()`,
/// `Display`, `FromStr`, kebab-case `Serialize`/`Deserialize`, [`ouro_config::NonSecret`],
/// optional `JsonSchema` (feature `schema`), and a compile-time [`API_VERSION`] assertion.
///
/// GPU dispatch constructors are gated behind `feature = "gpu"` (`CORE-001` N-4).
///
/// ```
/// ouro_render::register_looks! {
///     /// Example custom look enum.
///     pub enum DemoLook {
///         /// Solid quad look.
///         Flat = "flat" => quads(flat::draw),
///         /// Frosted GPU look.
///         Frosted = "frosted" => gpu(frosted::Frosted),
///     }
/// }
///
/// assert_eq!(DemoLook::ALL, &[DemoLook::Flat, DemoLook::Frosted]);
/// assert_eq!(DemoLook::Flat.as_str(), "flat");
/// assert!(!DemoLook::Flat.is_gpu());
/// assert!(DemoLook::Frosted.is_gpu());
/// ```
#[macro_export]
macro_rules! register_looks {
    (
        $(#[$enum_meta:meta])*
        $vis:vis enum $name:ident {
            $(
                $(#[$var_meta:meta])*
                $variant:ident = $str_name:literal => $kind:ident ( $target:path )
            ),+ $(,)?
        }
    ) => {
        const _: () = ::core::assert!(
            $crate::looks::API_VERSION.major == 1,
            "register_looks! requires ouro-render API_VERSION major == 1"
        );

        $(#[$enum_meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        $vis enum $name {
            $(
                $(#[$var_meta])*
                $variant,
            )+
        }

        impl $name {
            /// Every registered look in canonical order.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            /// Stable kebab-case configuration name of this look.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $str_name,)+
                }
            }

            /// `true` for GPU shader looks, `false` for quad-based fallback looks.
            #[must_use]
            pub const fn is_gpu(self) -> bool {
                match self {
                    $(Self::$variant => $crate::__look_is_gpu!($kind($target)),)+
                }
            }

            /// Look up a variant by its exact kebab-case configuration name.
            #[must_use]
            pub fn from_name(s: &str) -> ::core::option::Option<Self> {
                match s {
                    $($str_name => ::core::option::Option::Some(Self::$variant),)+
                    _ => ::core::option::Option::None,
                }
            }
        }

        impl ::core::fmt::Display for $name {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl ::core::str::FromStr for $name {
            type Err = $crate::error::RenderError;

            fn from_str(s: &str) -> ::core::result::Result<Self, Self::Err> {
                Self::from_name(s).ok_or_else(|| $crate::error::RenderError::unknown_look(s))
            }
        }

        impl $crate::__private::ouro_config::NonSecret for $name {}

        impl $crate::__private::serde::Serialize for $name {
            fn serialize<S: $crate::__private::serde::Serializer>(
                &self,
                serializer: S,
            ) -> ::core::result::Result<S::Ok, S::Error> {
                serializer.serialize_str(self.as_str())
            }
        }

        impl<'de> $crate::__private::serde::Deserialize<'de> for $name {
            fn deserialize<D: $crate::__private::serde::Deserializer<'de>>(
                deserializer: D,
            ) -> ::core::result::Result<Self, D::Error> {
                struct LookVisitor;

                impl $crate::__private::serde::de::Visitor<'_> for LookVisitor {
                    type Value = $name;

                    fn expecting(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                        f.write_str("a registered kebab-case look identifier")
                    }

                    fn visit_str<E: $crate::__private::serde::de::Error>(
                        self,
                        v: &str,
                    ) -> ::core::result::Result<Self::Value, E> {
                        $name::from_name(v).ok_or_else(|| {
                            E::unknown_variant(v, &[$($str_name),+])
                        })
                    }
                }

                deserializer.deserialize_str(LookVisitor)
            }
        }

        $crate::__private::ouro_config::__if_schema! {
            impl $crate::__private::ouro_config::__private::schemars::JsonSchema for $name {
                fn schema_name() -> ::std::borrow::Cow<'static, str> {
                    ::std::borrow::Cow::Borrowed(::core::stringify!($name))
                }

                fn schema_id() -> ::std::borrow::Cow<'static, str> {
                    ::std::borrow::Cow::Borrowed(::core::concat!(::core::module_path!(), "::", ::core::stringify!($name)))
                }

                fn json_schema(
                    _gen: &mut $crate::__private::ouro_config::__private::schemars::SchemaGenerator,
                ) -> $crate::__private::ouro_config::__private::schemars::Schema {
                    $crate::__private::ouro_config::__private::schemars::json_schema!({
                        "type": "string",
                        "enum": [$($str_name),+]
                    })
                }
            }
        }
    };
}

register_looks! {
    /// Built-in render look identifier (`render.look`, `render.surfaces.<role>.look`).
    ///
    /// ```
    /// use ouro_render::looks::LookId;
    ///
    /// assert_eq!(LookId::Solid.as_str(), "solid");
    /// assert_eq!(LookId::LiquidGlass.as_str(), "liquid-glass");
    /// assert_eq!(LookId::from_name("liquid-glass"), Some(LookId::LiquidGlass));
    /// assert_eq!(LookId::from_name("inherit"), None);
    /// ```
    #[derive(Default)]
    pub enum LookId {
        /// Quad-based fallback look drawn through the UI renderer on any backend.
        Solid = "solid" => quads(solid::draw),
        /// Liquid-glass GPU look backed by `liquid-rust`.
        #[default]
        LiquidGlass = "liquid-glass" => gpu(liquid::LiquidGlass),
    }
}

impl LookId {
    /// Encode this [`LookId`] into a compact `u8` for atomic storage.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Solid => 0,
            Self::LiquidGlass => 1,
        }
    }

    /// Decode a [`LookId`] from its compact `u8` representation.
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Solid),
            1 => Some(Self::LiquidGlass),
            _ => None,
        }
    }
}

/// Shared GPU handles passed to [`GpuLook`] implementations (`CORE-001` §"Standard API").
#[cfg(feature = "gpu")]
#[derive(Clone, Debug)]
pub struct Gpu {
    /// Shared wgpu device owned by the UI shell or standalone runner.
    pub device: wgpu::Device,
    /// Shared wgpu command queue.
    pub queue: wgpu::Queue,
    /// Selected adapter metadata (name, backend, driver).
    pub info: wgpu::AdapterInfo,
    /// Enabled device features.
    pub features: wgpu::Features,
}

/// Per-frame GPU input handed to [`GpuLook::prepare`] and [`GpuLook::encode`].
#[cfg(feature = "gpu")]
#[derive(Clone, Copy, Debug)]
pub struct FrameInput<'a> {
    /// Normalised sRGB backdrop texture view matching `size_px`.
    pub backdrop: &'a wgpu::TextureView,
    /// Physical target size `(width, height)`.
    pub size_px: (u32, u32),
    /// Logical-to-physical scale factor.
    pub scale: f32,
    /// `true` only on the frame that normalised a newly uploaded backdrop.
    pub content_changed: bool,
}

/// Contract implemented by every GPU shader look (`CORE-001` §"Standard API").
///
/// `solid` is not a [`GpuLook`] — it renders quads through [`crate::solid::draw`].
#[cfg(feature = "gpu")]
pub trait GpuLook: Sized + Send + 'static {
    /// Registered [`LookId`] of this GPU look.
    const ID: LookId;

    /// Create per-surface GPU resources for `target_format`.
    fn new(
        gpu: &Gpu,
        target_format: wgpu::TextureFormat,
    ) -> Result<Self, crate::error::RenderError>;

    /// Upload CPU-side buffers before encoding.
    fn prepare(
        &mut self,
        gpu: &Gpu,
        frame: &FrameInput<'_>,
        scene: &crate::scene::GlassScene,
    ) -> Result<(), crate::error::RenderError>;

    /// Record draw passes into the frame's shared command encoder.
    fn encode(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        frame: &FrameInput<'_>,
        scene: &crate::scene::GlassScene,
    );
}

/// Re-exported `iced_wgpu` shader primitive trait used by the GPU bridge (`CORE-001` Slice 3).
#[cfg(feature = "gpu")]
pub use iced_wgpu::primitive::{Pipeline as IcedPipeline, Primitive as IcedPrimitive};

/// Run a reactor-free future (such as wgpu device/scope resolution) on the calling thread
/// using `futures::executor::block_on` (`CORE-010` allow-list).
///
/// ```
/// use ouro_render::looks::block_on_reactor_free;
///
/// assert_eq!(block_on_reactor_free(core::future::ready(42_u32)), 42);
/// ```
#[cfg(feature = "gpu")]
#[must_use]
pub fn block_on_reactor_free<F: core::future::Future>(future: F) -> F::Output {
    futures::executor::block_on(future)
}
