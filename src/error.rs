//! Typed error values (`RenderError`, `GpuError`) carrying [`ouro_runtime::error::Trace`]
//! (`CORE-001` owner rules Q2/Q3 and `INTERFACES.md` E227).

use core::fmt;
use ouro_config::ConfigError;
use ouro_runtime::error::Trace;
use std::io;
use thiserror::Error;

/// Classification of a [`GpuError`].
///
/// ```
/// use ouro_render::error::{GpuError, GpuErrorKind};
///
/// let err = GpuError::validation("bad descriptor");
/// assert_eq!(err.kind(), GpuErrorKind::Validation);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuErrorKind {
    /// Vulkan / wgpu validation failure.
    Validation,
    /// GPU allocation or memory exhaustion.
    OutOfMemory,
    /// Internal backend or driver error.
    Internal,
}

impl fmt::Display for GpuErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation => f.write_str("validation"),
            Self::OutOfMemory => f.write_str("out of memory"),
            Self::Internal => f.write_str("internal"),
        }
    }
}

/// GPU-side error reported by scoped resource creation or per-frame encoding checks.
///
/// ```
/// use ouro_render::error::{GpuError, GpuErrorKind};
///
/// let err = GpuError::out_of_memory("allocation failed");
/// assert_eq!(err.kind(), GpuErrorKind::OutOfMemory);
/// assert_eq!(err.message(), "allocation failed");
/// ```
#[derive(Debug, Error)]
#[error("GPU {kind} error: {message}")]
pub struct GpuError {
    kind: GpuErrorKind,
    message: String,
    trace: Trace,
}

impl GpuError {
    /// Create a validation [`GpuError`].
    ///
    /// ```
    /// use ouro_render::error::{GpuError, GpuErrorKind};
    ///
    /// let err = GpuError::validation("incompatible format");
    /// assert_eq!(err.kind(), GpuErrorKind::Validation);
    /// ```
    #[must_use]
    pub fn validation(message: impl Into<String>) -> Self {
        Self {
            kind: GpuErrorKind::Validation,
            message: message.into(),
            trace: Trace::capture(),
        }
    }

    /// Create an out-of-memory [`GpuError`].
    ///
    /// ```
    /// use ouro_render::error::{GpuError, GpuErrorKind};
    ///
    /// let err = GpuError::out_of_memory("vram exhausted");
    /// assert_eq!(err.kind(), GpuErrorKind::OutOfMemory);
    /// ```
    #[must_use]
    pub fn out_of_memory(message: impl Into<String>) -> Self {
        Self {
            kind: GpuErrorKind::OutOfMemory,
            message: message.into(),
            trace: Trace::capture(),
        }
    }

    /// Create an internal [`GpuError`].
    ///
    /// ```
    /// use ouro_render::error::{GpuError, GpuErrorKind};
    ///
    /// let err = GpuError::internal("device internal error");
    /// assert_eq!(err.kind(), GpuErrorKind::Internal);
    /// ```
    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            kind: GpuErrorKind::Internal,
            message: message.into(),
            trace: Trace::capture(),
        }
    }

    /// Error category.
    #[must_use]
    pub const fn kind(&self) -> GpuErrorKind {
        self.kind
    }

    /// Diagnostic message reported by the GPU backend.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Creation-site trace captured in dev builds (or with `feature = "error-trace"`).
    #[must_use]
    pub const fn trace(&self) -> &Trace {
        &self.trace
    }
}

/// Classification of a [`RenderError`].
///
/// ```
/// use ouro_render::error::{RenderError, RenderErrorKind};
///
/// let err = RenderError::poisoned("backdrop_slot");
/// assert_eq!(err.kind(), RenderErrorKind::Poisoned);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RenderErrorKind {
    /// A mutex or shared lock was poisoned.
    Poisoned,
    /// Invalid caller argument (e.g. zero size or non-positive scale).
    InvalidArgument,
    /// Unrecognised look identifier.
    UnknownLook,
    /// Wrapped GPU validation error.
    GpuValidation,
    /// Wrapped GPU out-of-memory error.
    GpuOutOfMemory,
    /// Wrapped GPU internal error.
    GpuInternal,
    /// Configuration read or write failure.
    Config,
    /// I/O error writing CLI output.
    Io,
}

#[derive(Debug, Error)]
enum RenderErrorInner {
    #[error("poisoned lock: {context}")]
    Poisoned { context: &'static str },
    #[error("invalid argument: {message}")]
    InvalidArgument { message: String },
    #[error("unknown look identifier: {input:?}")]
    UnknownLook { input: String },
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error("configuration error")]
    Config(#[source] ConfigError),
    #[error("I/O error")]
    Io(#[source] io::Error),
}

/// Typed error returned by fallible `ouro-render` APIs.
///
/// Underlying foreign errors are kept private and exposed only through
/// [`std::error::Error::source`] (E227).
///
/// ```
/// use ouro_render::error::{RenderError, RenderErrorKind};
///
/// let err = RenderError::unknown_look("inherit");
/// assert_eq!(err.kind(), RenderErrorKind::UnknownLook);
/// ```
#[derive(Debug, Error)]
#[error("{inner}")]
pub struct RenderError {
    #[source]
    inner: Box<RenderErrorInner>,
    trace: Trace,
}

impl RenderError {
    /// Create a [`RenderErrorKind::Poisoned`] error naming the poisoned lock.
    ///
    /// ```
    /// use ouro_render::error::{RenderError, RenderErrorKind};
    ///
    /// let err = RenderError::poisoned("scene");
    /// assert_eq!(err.kind(), RenderErrorKind::Poisoned);
    /// assert!(err.to_string().contains("scene"));
    /// ```
    #[must_use]
    pub fn poisoned(context: &'static str) -> Self {
        Self {
            inner: Box::new(RenderErrorInner::Poisoned { context }),
            trace: Trace::capture(),
        }
    }

    /// Create a [`RenderErrorKind::InvalidArgument`] error.
    ///
    /// ```
    /// use ouro_render::error::{RenderError, RenderErrorKind};
    ///
    /// let err = RenderError::invalid_argument("scale must be positive");
    /// assert_eq!(err.kind(), RenderErrorKind::InvalidArgument);
    /// ```
    #[must_use]
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self {
            inner: Box::new(RenderErrorInner::InvalidArgument {
                message: message.into(),
            }),
            trace: Trace::capture(),
        }
    }

    /// Create a [`RenderErrorKind::UnknownLook`] error for an unrecognised look name.
    ///
    /// ```
    /// use ouro_render::error::{RenderError, RenderErrorKind};
    ///
    /// let err = RenderError::unknown_look("custom");
    /// assert_eq!(err.kind(), RenderErrorKind::UnknownLook);
    /// ```
    #[must_use]
    pub fn unknown_look(input: impl Into<String>) -> Self {
        Self {
            inner: Box::new(RenderErrorInner::UnknownLook {
                input: input.into(),
            }),
            trace: Trace::capture(),
        }
    }

    /// Error category.
    #[must_use]
    pub fn kind(&self) -> RenderErrorKind {
        match self.inner.as_ref() {
            RenderErrorInner::Poisoned { .. } => RenderErrorKind::Poisoned,
            RenderErrorInner::InvalidArgument { .. } => RenderErrorKind::InvalidArgument,
            RenderErrorInner::UnknownLook { .. } => RenderErrorKind::UnknownLook,
            RenderErrorInner::Gpu(g) => match g.kind() {
                GpuErrorKind::Validation => RenderErrorKind::GpuValidation,
                GpuErrorKind::OutOfMemory => RenderErrorKind::GpuOutOfMemory,
                GpuErrorKind::Internal => RenderErrorKind::GpuInternal,
            },
            RenderErrorInner::Config(_) => RenderErrorKind::Config,
            RenderErrorInner::Io(_) => RenderErrorKind::Io,
        }
    }

    /// Creation-site trace captured in dev builds (or with `feature = "error-trace"`).
    #[must_use]
    pub const fn trace(&self) -> &Trace {
        &self.trace
    }
}

impl From<GpuError> for RenderError {
    fn from(err: GpuError) -> Self {
        Self {
            inner: Box::new(RenderErrorInner::Gpu(err)),
            trace: Trace::capture(),
        }
    }
}

impl From<ConfigError> for RenderError {
    fn from(err: ConfigError) -> Self {
        Self {
            inner: Box::new(RenderErrorInner::Config(err)),
            trace: Trace::capture(),
        }
    }
}

impl From<io::Error> for RenderError {
    fn from(err: io::Error) -> Self {
        Self {
            inner: Box::new(RenderErrorInner::Io(err)),
            trace: Trace::capture(),
        }
    }
}
