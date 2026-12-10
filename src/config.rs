//! Configuration section [`RenderConfig`] declared via [`ouro_config::section!`]
//! under namespace `"render"` (`CORE-001` + `CORE-002` keys hosted here per `R3-3`).

use crate::looks::LookId;
use core::fmt;
use ouro_config::{EnumMap, FieldErrorKind};
use ouro_theme::SurfaceRole;
use serde::{Deserialize, Serialize};

macro_rules! with_schema_derive {
    ($(#[$meta:meta])* $vis:vis $kind:ident $name:ident $($rest:tt)*) => {
        ouro_config::__if_schema_else! {
            [
                $(#[$meta])*
                #[derive(ouro_config::__private::schemars::JsonSchema)]
                #[schemars(crate = "ouro_config::__private::schemars")]
                $vis $kind $name $($rest)*
            ]
            [
                $(#[$meta])*
                $vis $kind $name $($rest)*
            ]
        }
    };
}

/// Data-only adapter power preference matching `wgpu::PowerPreference` without pulling `wgpu`.
///
/// ```
/// use ouro_render::config::{AdapterPreference, PowerPreference};
///
/// assert_eq!(
///     AdapterPreference::Discrete.to_power_preference(),
///     PowerPreference::HighPerformance
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PowerPreference {
    /// Let the Vulkan loader / backend choose.
    None,
    /// Prefer the low-power / integrated GPU.
    LowPower,
    /// Prefer the high-performance / discrete GPU.
    HighPerformance,
}

/// Data-only swapchain present mode derived from `render.vsync` without pulling `wgpu`.
///
/// ```
/// use ouro_render::config::PresentMode;
///
/// assert_eq!(PresentMode::from_vsync(true), PresentMode::AutoVsync);
/// assert_eq!(PresentMode::from_vsync(false), PresentMode::AutoNoVsync);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PresentMode {
    /// Synchronised to display vblank (`render.vsync = true`).
    AutoVsync,
    /// Immediate / mailbox without forced vblank wait (`render.vsync = false`).
    AutoNoVsync,
}

impl PresentMode {
    /// Map `render.vsync` to the data-only [`PresentMode`].
    ///
    /// ```
    /// use ouro_render::config::PresentMode;
    ///
    /// assert_eq!(PresentMode::from_vsync(true), PresentMode::AutoVsync);
    /// ```
    #[must_use]
    pub const fn from_vsync(vsync: bool) -> Self {
        if vsync {
            Self::AutoVsync
        } else {
            Self::AutoNoVsync
        }
    }
}

with_schema_derive! {
    /// Configured GPU adapter preference (`render.adapter`).
    ///
    /// ```
    /// use ouro_render::config::{AdapterPreference, PowerPreference};
    ///
    /// assert_eq!(AdapterPreference::default(), AdapterPreference::Discrete);
    /// assert_eq!(AdapterPreference::Auto.to_power_preference(), PowerPreference::None);
    /// ```
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum AdapterPreference {
        /// Prefer the discrete GPU (default).
        #[default]
        Discrete,
        /// Prefer the integrated GPU.
        Integrated,
        /// No preference; let the backend select.
        Auto,
    }
}

impl AdapterPreference {
    /// Stable lowercase configuration value.
    ///
    /// ```
    /// use ouro_render::config::AdapterPreference;
    ///
    /// assert_eq!(AdapterPreference::Discrete.as_str(), "discrete");
    /// ```
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Discrete => "discrete",
            Self::Integrated => "integrated",
            Self::Auto => "auto",
        }
    }

    /// Map this preference to [`PowerPreference`].
    ///
    /// ```
    /// use ouro_render::config::{AdapterPreference, PowerPreference};
    ///
    /// assert_eq!(
    ///     AdapterPreference::Integrated.to_power_preference(),
    ///     PowerPreference::LowPower
    /// );
    /// ```
    #[must_use]
    pub const fn to_power_preference(self) -> PowerPreference {
        match self {
            Self::Discrete => PowerPreference::HighPerformance,
            Self::Integrated => PowerPreference::LowPower,
            Self::Auto => PowerPreference::None,
        }
    }
}

impl fmt::Display for AdapterPreference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

with_schema_derive! {
    /// Per-power-plan adapter choice (`render.adapter_by_plan.*`, `CORE-002`).
    ///
    /// ```
    /// use ouro_render::config::{PlanAdapter, PowerPreference};
    ///
    /// assert_eq!(
    ///     PlanAdapter::Discrete.to_power_preference(),
    ///     PowerPreference::HighPerformance
    /// );
    /// ```
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum PlanAdapter {
        /// Use the discrete GPU.
        #[default]
        Discrete,
        /// Use the integrated GPU.
        Integrated,
    }
}

impl PlanAdapter {
    /// Stable lowercase configuration value.
    ///
    /// ```
    /// use ouro_render::config::PlanAdapter;
    ///
    /// assert_eq!(PlanAdapter::Integrated.as_str(), "integrated");
    /// ```
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Discrete => "discrete",
            Self::Integrated => "integrated",
        }
    }

    /// Map this per-plan adapter choice to [`PowerPreference`].
    ///
    /// ```
    /// use ouro_render::config::{PlanAdapter, PowerPreference};
    ///
    /// assert_eq!(
    ///     PlanAdapter::Integrated.to_power_preference(),
    ///     PowerPreference::LowPower
    /// );
    /// ```
    #[must_use]
    pub const fn to_power_preference(self) -> PowerPreference {
        match self {
            Self::Discrete => PowerPreference::HighPerformance,
            Self::Integrated => PowerPreference::LowPower,
        }
    }
}

impl fmt::Display for PlanAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

with_schema_derive! {
    /// GPU timestamp query mode (`render.gpu_timing`).
    ///
    /// ```
    /// use ouro_render::config::GpuTimingMode;
    ///
    /// assert_eq!(GpuTimingMode::default(), GpuTimingMode::Off);
    /// ```
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum GpuTimingMode {
        /// Disabled (default).
        #[default]
        Off,
        /// Sample 1 frame in 60.
        Sampled,
        /// Record GPU timestamps on every frame.
        Always,
    }
}

with_schema_derive! {
    /// Policy for switching GPUs while a surface is visible (`render.switch_visible`, `CORE-002`).
    ///
    /// ```
    /// use ouro_render::config::SwitchVisiblePolicy;
    ///
    /// assert_eq!(SwitchVisiblePolicy::default(), SwitchVisiblePolicy::Defer);
    /// ```
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum SwitchVisiblePolicy {
        /// Wait until the surface is idle or closed (default).
        #[default]
        Defer,
        /// Force a relaunch after `render.switch_defer_max_s`.
        Relaunch,
    }
}

#[cfg(feature = "fault-injection")]
with_schema_derive! {
    /// Test-only GPU fault injection mode (`render.dev.fault`, `feature = "fault-injection"`,
    /// `CORE-001` acceptance 13). Never compiled into packaged builds.
    ///
    /// ```
    /// use ouro_render::config::DevFault;
    ///
    /// assert_eq!(DevFault::default(), DevFault::None);
    /// assert_eq!(DevFault::LookLiveCreate.as_str(), "look-live-create");
    /// ```
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "kebab-case")]
    pub enum DevFault {
        /// No fault injected (default).
        #[default]
        None,
        /// Invalid pipeline descriptor inside `GpuLook::new` (13a).
        LookPipeline,
        /// Incompatible attachment format in the look-validation frame (13b).
        LookEncode,
        /// Incompatible attachment format on a live frame after validation (13c, 13d).
        LookEncodeLive,
        /// Oversized frame forcing `liquid-rust`'s lazy `Pyramid::new` to fail (13g).
        LookLiveCreate,
        /// Incompatible attachment format in the runner's own pass (13e).
        RunnerEncode,
        /// Explicit `Device::destroy()` triggering device loss (13e).
        DeviceDestroy,
    }
}

#[cfg(feature = "fault-injection")]
impl DevFault {
    /// Stable kebab-case configuration name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::LookPipeline => "look-pipeline",
            Self::LookEncode => "look-encode",
            Self::LookEncodeLive => "look-encode-live",
            Self::LookLiveCreate => "look-live-create",
            Self::RunnerEncode => "runner-encode",
            Self::DeviceDestroy => "device-destroy",
        }
    }

    /// Parse a kebab-case fault name.
    #[must_use]
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "none" => Some(Self::None),
            "look-pipeline" => Some(Self::LookPipeline),
            "look-encode" => Some(Self::LookEncode),
            "look-encode-live" => Some(Self::LookEncodeLive),
            "look-live-create" => Some(Self::LookLiveCreate),
            "runner-encode" => Some(Self::RunnerEncode),
            "device-destroy" => Some(Self::DeviceDestroy),
            _ => None,
        }
    }
}

#[cfg(feature = "fault-injection")]
impl fmt::Display for DevFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(feature = "fault-injection")]
ouro_config::non_secret_type!(DevFault);

#[cfg(feature = "fault-injection")]
ouro_config::section_type! {
    /// Test-only developer fault-injection settings (`render.dev.*`, `feature = "fault-injection"`).
    ///
    /// ```
    /// use ouro_render::config::{DevFault, RenderDevConfig};
    ///
    /// let cfg = RenderDevConfig::default();
    /// assert_eq!(*cfg.fault(), DevFault::None);
    /// ```
    pub struct RenderDevConfig {
        /// Fault to inject for acceptance 13 GPU error tests (`render.dev.fault`).
        fault: DevFault = DevFault::None;
    }
}

ouro_config::non_secret_type!(
    AdapterPreference,
    PlanAdapter,
    GpuTimingMode,
    SwitchVisiblePolicy
);

ouro_config::section_type! {
    /// Per-surface render overrides (`render.surfaces.<SurfaceRole>.*`).
    ///
    /// ```
    /// use ouro_render::config::SurfaceRenderConfig;
    ///
    /// let cfg = SurfaceRenderConfig::default();
    /// assert_eq!(*cfg.look(), None);
    /// ```
    pub struct SurfaceRenderConfig {
        /// Optional look override for this surface role (`None` inherits `render.look`).
        look: Option<LookId> = None;
    }
}

ouro_config::section_type! {
    /// Retry budgets for render device and look operations (`render.retry.*`).
    ///
    /// ```
    /// use ouro_render::config::RenderRetryConfig;
    ///
    /// let cfg = RenderRetryConfig::default();
    /// assert_eq!(*cfg.device_request(), 1);
    /// assert_eq!(*cfg.prewarm(), 1);
    /// assert_eq!(*cfg.look_oom(), 3);
    /// ```
    pub struct RenderRetryConfig {
        /// Device request retries without optional features before exit 78 (`0..=5`).
        device_request: u8 = 1, range = 0..=5;
        /// Pre-warm retries on open before marking the surface look failed (`0..=5`).
        prewarm: u8 = 1, range = 0..=5;
        /// Glass look retries after GPU out-of-memory before failing for the session (`0..=10`).
        look_oom: u8 = 3, range = 0..=10;
    }
}

ouro_config::section_type! {
    /// Liquid-glass look parameters (`render.liquid_glass.*`).
    ///
    /// ```
    /// use ouro_render::config::LiquidGlassConfig;
    ///
    /// let cfg = LiquidGlassConfig::default();
    /// assert!(*cfg.glass_on_glass());
    /// assert_eq!(*cfg.light_angle_deg(), None);
    /// ```
    pub struct LiquidGlassConfig {
        /// Enable glass-on-glass refraction across nested containers.
        glass_on_glass: bool = true;
        /// Optional override for the specular light angle in degrees (`0.0..360.0`).
        light_angle_deg: Option<f32> = None;
    }
}

ouro_config::section_type! {
    /// Per-power-plan adapter mapping (`render.adapter_by_plan.*`, `CORE-002`).
    ///
    /// ```
    /// use ouro_render::config::{AdapterByPlanConfig, PlanAdapter};
    ///
    /// let cfg = AdapterByPlanConfig::default();
    /// assert_eq!(*cfg.performance(), PlanAdapter::Discrete);
    /// assert_eq!(*cfg.balanced(), PlanAdapter::Integrated);
    /// assert_eq!(*cfg.power_saver(), PlanAdapter::Integrated);
    /// ```
    pub struct AdapterByPlanConfig {
        /// Adapter used under the `performance` power plan.
        performance: PlanAdapter = PlanAdapter::Discrete;
        /// Adapter used under the `balanced` power plan.
        balanced: PlanAdapter = PlanAdapter::Integrated;
        /// Adapter used under the `power_saver` power plan.
        power_saver: PlanAdapter = PlanAdapter::Integrated;
    }
}

ouro_config::section_type! {
    /// Vulkan loader ICD filter globs (`render.gpu.icd_select.*`, `CORE-002`).
    ///
    /// ```
    /// use ouro_render::config::GpuIcdSelectConfig;
    ///
    /// let cfg = GpuIcdSelectConfig::default();
    /// assert_eq!(cfg.integrated(), "auto");
    /// assert_eq!(cfg.discrete(), "nvidia_icd*");
    /// ```
    pub struct GpuIcdSelectConfig {
        /// ICD loader glob for integrated GPU (`"auto"` resolves from `boot_vga` vendor).
        integrated: String = String::from("auto");
        /// ICD loader glob for discrete GPU.
        discrete: String = String::from("nvidia_icd*");
    }
}

ouro_config::section_type! {
    /// Retry budgets for GPU relaunch and fallback (`render.gpu.retry.*`, `CORE-002`).
    ///
    /// ```
    /// use ouro_render::config::GpuRetryConfig;
    ///
    /// let cfg = GpuRetryConfig::default();
    /// assert_eq!(*cfg.other_gpu(), 1);
    /// assert_eq!(*cfg.relaunch(), 1);
    /// ```
    pub struct GpuRetryConfig {
        /// Re-exec retries with the other GPU after `Report(Failed)` (`0..=3`).
        other_gpu: u8 = 1, range = 0..=3;
        /// `execve` retries at the next idle point before reporting `Failed` (`0..=5`).
        relaunch: u8 = 1, range = 0..=5;
    }
}

ouro_config::section_type! {
    /// Switchable-GPU policy settings (`render.gpu.*`, `CORE-002`).
    ///
    /// ```
    /// use ouro_render::config::RenderGpuConfig;
    ///
    /// let cfg = RenderGpuConfig::default();
    /// assert!(*cfg.require_rtd3());
    /// assert!(cfg.external_units().is_empty());
    /// ```
    pub struct RenderGpuConfig {
        /// Keep auto-switching inactive until NVIDIA RTD3 runtime power management is enabled.
        require_rtd3: bool = true;
        /// Per-GPU Vulkan loader ICD globs (`render.gpu.icd_select.*`).
        icd_select: GpuIcdSelectConfig = GpuIcdSelectConfig::default();
        /// Optional systemd user units restarted on GPU decision changes.
        external_units: Vec<String> = Vec::new();
        /// Retry budgets for GPU fallback and relaunch (`render.gpu.retry.*`).
        retry: GpuRetryConfig = GpuRetryConfig::default();
    }
}

fn check_nested_errors(errors: Vec<ouro_config::FieldError>) -> Result<(), FieldErrorKind> {
    if let Some(first) = errors.into_iter().next() {
        Err(first.kind)
    } else {
        Ok(())
    }
}

fn validate_retry(cfg: &RenderRetryConfig) -> Result<(), FieldErrorKind> {
    let mut errors = Vec::new();
    cfg.validate("render.retry", &mut errors);
    check_nested_errors(errors)
}

fn validate_liquid_glass(cfg: &LiquidGlassConfig) -> Result<(), FieldErrorKind> {
    if let Some(angle) = *cfg.light_angle_deg()
        && (!angle.is_finite() || !(0.0..360.0).contains(&angle))
    {
        return Err(FieldErrorKind::OutOfRange {
            expected: "0.0..360.0",
        });
    }
    Ok(())
}

fn validate_gpu(cfg: &RenderGpuConfig) -> Result<(), FieldErrorKind> {
    if cfg.icd_select().integrated().trim().is_empty() {
        return Err(FieldErrorKind::InvalidFormat {
            expected: "non-empty ICD glob",
        });
    }
    if cfg.icd_select().discrete().trim().is_empty() {
        return Err(FieldErrorKind::InvalidFormat {
            expected: "non-empty ICD glob",
        });
    }
    let mut errors = Vec::new();
    cfg.retry().validate("render.gpu.retry", &mut errors);
    check_nested_errors(errors)
}

macro_rules! define_render_config {
    ($($extra:tt)*) => {
        ouro_config::section! {
            /// Complete `render.*` configuration section (`CORE-001` + `CORE-002` keys per `R3-3`).
            ///
            /// ```
            /// use ouro_config::Section;
            /// use ouro_render::config::RenderConfig;
            /// use ouro_render::looks::LookId;
            ///
            /// assert_eq!(RenderConfig::NAMESPACE, "render");
            /// let cfg = RenderConfig::default();
            /// assert_eq!(*cfg.look(), LookId::LiquidGlass);
            /// ```
            pub struct RenderConfig in "render" (version = 1) {
                /// Active render look (`solid` or `liquid-glass`).
                look: LookId = LookId::LiquidGlass, reload = hot;
                /// Per-surface look overrides keyed by `ouro_theme::SurfaceRole`.
                surfaces: EnumMap<SurfaceRole, SurfaceRenderConfig> = EnumMap::new(), reload = hot;
                /// GPU adapter preference when `render.auto_switch` is off or not effective.
                adapter: AdapterPreference = AdapterPreference::Discrete, reload = restart;
                /// Synchronise frame presentation to display vblank.
                vsync: bool = true, reload = hot;
                /// Frame-rate cap; `0` follows display rate, otherwise `30..=480`.
                max_fps: u16 = 0, range = 0 | 30..=480, reload = hot;
                /// Seconds before dropping inactive look GPU state (`0..=3600`).
                release_unused_after_s: u32 = 30, range = 0..=3600, reload = hot;
                /// Retain the active look GPU state while a daemon surface is hidden.
                keep_hidden_state: bool = true, reload = hot;
                /// Pre-warm GPU look state offscreen at daemon startup.
                prewarm: bool = true, reload = restart;
                /// GPU timestamp query reporting mode (`off`, `sampled`, `always`).
                gpu_timing: GpuTimingMode = GpuTimingMode::Off, reload = hot;
                /// Retry budgets for device requests, pre-warm, and look OOM recovery.
                retry: RenderRetryConfig = RenderRetryConfig::default(), check = validate_retry, reload = hot;
                /// Liquid-glass look parameters (`render.liquid_glass.*`).
                liquid_glass: LiquidGlassConfig = LiquidGlassConfig::default(), check = validate_liquid_glass, reload = hot;
                /// Enable automatic GPU switching by power plan on switchable laptops (`CORE-002`).
                auto_switch: bool = true, reload = hot;
                /// Mapping from power plan to target GPU adapter (`CORE-002`).
                adapter_by_plan: AdapterByPlanConfig = AdapterByPlanConfig::default(), reload = hot;
                /// Allow switching to integrated GPU while on AC power (`CORE-002`).
                auto_switch_on_ac: bool = false, reload = hot;
                /// Plan-change debounce window in milliseconds (`0..=60000`, `CORE-002`).
                switch_debounce_ms: u32 = 1500, range = 0..=60_000, reload = hot;
                /// Policy when a GPU switch occurs while a surface is visible (`CORE-002`).
                switch_visible: SwitchVisiblePolicy = SwitchVisiblePolicy::Defer, reload = hot;
                /// Maximum defer duration in seconds when `switch_visible = relaunch` (`10..=86400`, `CORE-002`).
                switch_defer_max_s: u32 = 600, range = 10..=86_400, reload = hot;
                /// Switchable-GPU RTD3, ICD filter, external unit, and retry settings (`CORE-002`).
                gpu: RenderGpuConfig = RenderGpuConfig::default(), check = validate_gpu, reload = hot;
                $($extra)*
            }
        }
    };
}

#[cfg(not(feature = "fault-injection"))]
define_render_config!();

#[cfg(feature = "fault-injection")]
define_render_config! {
    /// Test-only GPU fault injection settings (`render.dev.*`, `feature = "fault-injection"`).
    dev: RenderDevConfig = RenderDevConfig::default(), reload = hot;
}

impl RenderConfig {
    /// Resolve [`PowerPreference`] from `render.adapter`.
    ///
    /// ```
    /// use ouro_render::config::{PowerPreference, RenderConfig};
    ///
    /// let cfg = RenderConfig::default();
    /// assert_eq!(cfg.power_preference(), PowerPreference::HighPerformance);
    /// ```
    #[must_use]
    pub fn power_preference(&self) -> PowerPreference {
        self.adapter().to_power_preference()
    }

    /// Resolve [`PresentMode`] from `render.vsync`.
    ///
    /// ```
    /// use ouro_render::config::{PresentMode, RenderConfig};
    ///
    /// let cfg = RenderConfig::default();
    /// assert_eq!(cfg.present_mode(), PresentMode::AutoVsync);
    /// ```
    #[must_use]
    pub fn present_mode(&self) -> PresentMode {
        PresentMode::from_vsync(*self.vsync())
    }

    /// Resolve the configured [`LookId`] for a surface role (`None` for xdg windows),
    /// inheriting `render.look` when no per-role override is set.
    ///
    /// ```
    /// use ouro_render::config::RenderConfig;
    /// use ouro_render::looks::LookId;
    /// use ouro_theme::SurfaceRole;
    ///
    /// let cfg = RenderConfig::default();
    /// assert_eq!(cfg.look_for_surface(None), LookId::LiquidGlass);
    /// assert_eq!(cfg.look_for_surface(Some(SurfaceRole::Panel)), LookId::LiquidGlass);
    /// ```
    #[must_use]
    pub fn look_for_surface(&self, role: Option<SurfaceRole>) -> LookId {
        role.and_then(|r| self.surfaces().get(r))
            .and_then(|surface| *surface.look())
            .unwrap_or(*self.look())
    }
}
