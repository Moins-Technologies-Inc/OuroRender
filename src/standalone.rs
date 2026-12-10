//! Standalone Vulkan device creation helper (`feature = "standalone"`; `CORE-001` §"Standard API").
//!
//! Used by GPU integration tests, benchmarks, and standalone adapters (such as the Ironbar
//! adapter) without starting an `iced` shell. Uses `futures::executor::block_on` for
//! reactor-free `wgpu` futures (`CORE-010` allow-list) and enforces Vulkan-only + sRGB checks.

use std::sync::OnceLock;

use tracing::{info, warn};

use crate::config::{AdapterPreference, PowerPreference};
use crate::error::{GpuError, RenderError};
use crate::looks::{API_VERSION, Gpu, block_on_reactor_free};

/// Adapter selection parameters for [`standalone`].
///
/// ```
/// use ouro_render::config::AdapterPreference;
/// use ouro_render::standalone::AdapterSelection;
///
/// let sel = AdapterSelection::new(AdapterPreference::Discrete);
/// assert_eq!(sel.preference, AdapterPreference::Discrete);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AdapterSelection {
    /// Configured GPU adapter preference (`render.adapter`).
    pub preference: AdapterPreference,
}

impl AdapterSelection {
    /// Construct an [`AdapterSelection`] from an [`AdapterPreference`].
    #[must_use]
    pub const fn new(preference: AdapterPreference) -> Self {
        Self { preference }
    }

    /// Map this selection to [`wgpu::PowerPreference`].
    #[must_use]
    pub const fn to_wgpu_power_preference(self) -> wgpu::PowerPreference {
        match self.preference.to_power_preference() {
            PowerPreference::None => wgpu::PowerPreference::None,
            PowerPreference::LowPower => wgpu::PowerPreference::LowPower,
            PowerPreference::HighPerformance => wgpu::PowerPreference::HighPerformance,
        }
    }
}

impl From<AdapterPreference> for AdapterSelection {
    fn from(preference: AdapterPreference) -> Self {
        Self { preference }
    }
}

/// Validate that `format` is an sRGB texture format (`CORE-001` §"Device, adapter and errors").
///
/// ```
/// use ouro_render::standalone::ensure_srgb_format;
///
/// assert!(ensure_srgb_format(wgpu::TextureFormat::Rgba8UnormSrgb).is_ok());
/// assert!(ensure_srgb_format(wgpu::TextureFormat::Rgba8Unorm).is_err());
/// ```
pub fn ensure_srgb_format(format: wgpu::TextureFormat) -> Result<wgpu::TextureFormat, RenderError> {
    if format.is_srgb() {
        Ok(format)
    } else {
        warn!(format = ?format, "non-sRGB surface format rejected");
        Err(RenderError::invalid_argument(format!(
            "surface format must be sRGB, got {format:?}"
        )))
    }
}

/// Pick the first sRGB format offered by a surface capability list (`CORE-001` §"Failure").
///
/// ```
/// use ouro_render::standalone::select_srgb_format;
///
/// let picked = select_srgb_format(&[
///     wgpu::TextureFormat::Bgra8Unorm,
///     wgpu::TextureFormat::Bgra8UnormSrgb,
/// ]);
/// assert_eq!(picked.ok(), Some(wgpu::TextureFormat::Bgra8UnormSrgb));
/// ```
pub fn select_srgb_format(
    formats: &[wgpu::TextureFormat],
) -> Result<wgpu::TextureFormat, RenderError> {
    if let Some(&fmt) = formats.iter().find(|f| f.is_srgb()) {
        Ok(fmt)
    } else {
        warn!(offered = ?formats, "no sRGB surface format offered by adapter");
        Err(RenderError::invalid_argument(
            "no sRGB surface format offered by adapter",
        ))
    }
}

/// Shared Vulkan [`wgpu::Instance`] so every [`wgpu::Device`] created by [`standalone`] gets a
/// unique `DeviceId` within one `wgpu_core::Global` context.
static STANDALONE_INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();

/// Create a standalone Vulkan [`Gpu`] device and queue (`CORE-001` §"Standard API").
///
/// Uses `wgpu::Backends::VULKAN` exclusively (no GL/Metal/DX12 fallback) and resolves the
/// reactor-free adapter/device futures via [`block_on_reactor_free`].
pub fn standalone(sel: AdapterSelection, want: wgpu::Features) -> Result<Gpu, RenderError> {
    let instance = STANDALONE_INSTANCE.get_or_init(|| {
        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        })
    });

    let adapter = block_on_reactor_free(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: sel.to_wgpu_power_preference(),
        force_fallback_adapter: false,
        compatible_surface: None,
        ..wgpu::RequestAdapterOptions::default()
    }))
    .map_err(|err| RenderError::from(GpuError::internal(format!("no Vulkan adapter: {err}"))))?;

    let info = adapter.get_info();
    let available = adapter.features();
    let missing = want - available;
    if !missing.is_empty() {
        return Err(RenderError::invalid_argument(format!(
            "requested wgpu features {missing:?} not supported by adapter {}",
            info.name
        )));
    }

    let (device, queue) = block_on_reactor_free(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("ouro-render standalone"),
        required_features: want,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .map_err(|err| {
        RenderError::from(GpuError::internal(format!("request_device failed: {err}")))
    })?;

    let features = device.features();
    info!(
        adapter.name = %info.name,
        adapter.vendor = info.vendor,
        adapter.device_type = ?info.device_type,
        adapter.backend = ?info.backend,
        adapter.driver = %info.driver,
        features = ?features,
        api_version = %API_VERSION,
        "standalone Vulkan GPU initialised"
    );

    Ok(Gpu {
        device,
        queue,
        info,
        features,
    })
}
