//! Startup environment-override detection table (`CORE-001` acceptance 14).
//!
//! Recognises variables set by the `CORE-002` launcher (`OURO_GPU_LAUNCH`) and by
//! `ouro_runtime::main_init!` PID-scoped self re-exec (`OURO_INIT_REEXEC=<pid>`).

use crate::config::AdapterPreference;
use ouro_runtime::child_env::{LAUNCH_MARKER, REEXEC_MARKER};
use std::collections::HashSet;

/// Environment variables that override GPU, Vulkan loader, or iced backend selection.
///
/// Each variable set by the user logs at `WARN`; variables listed in `OURO_GPU_LAUNCH`
/// or `VK_LOADER_LAYERS_DISABLE` under a PID-matching `OURO_INIT_REEXEC=<pid>` log at `INFO`.
pub const WATCHED_ENV_VARS: &[&str] = &[
    "WGPU_POWER_PREF",
    "WGPU_BACKEND",
    "WGPU_ADAPTER_NAME",
    "ICED_BACKEND",
    "ICED_PRESENT_MODE",
    "VK_LOADER_DRIVERS_SELECT",
    "VK_LOADER_DRIVERS_DISABLE",
    "VK_LOADER_LAYERS_DISABLE",
    "VK_DRIVER_FILES",
    "VK_ICD_FILENAMES",
    "__NV_PRIME_RENDER_OFFLOAD",
    "__VK_LAYER_NV_optimus",
    "DRI_PRIME",
    "MESA_VK_DEVICE_SELECT",
];

/// Provenance of a detected render environment override.
///
/// ```
/// use ouro_render::env::EnvOverrideSource;
///
/// assert_ne!(EnvOverrideSource::User, EnvOverrideSource::Launcher);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EnvOverrideSource {
    /// Set externally by the user or session environment (logged at `WARN`).
    User,
    /// Listed in `OURO_GPU_LAUNCH=<generation>:<NAME>[,<NAME>...]` (logged at `INFO`).
    Launcher,
    /// `VK_LOADER_LAYERS_DISABLE` set under a PID-matching `OURO_INIT_REEXEC=<pid>` from `main_init!` (logged at `INFO`).
    InitReexec,
}

impl EnvOverrideSource {
    /// Stable lowercase source label.
    ///
    /// ```
    /// use ouro_render::env::EnvOverrideSource;
    ///
    /// assert_eq!(EnvOverrideSource::User.as_str(), "user");
    /// assert_eq!(EnvOverrideSource::Launcher.as_str(), "launcher");
    /// assert_eq!(EnvOverrideSource::InitReexec.as_str(), "init-reexec");
    /// ```
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Launcher => "launcher",
            Self::InitReexec => "init-reexec",
        }
    }
}

/// One detected environment override from [`WATCHED_ENV_VARS`].
///
/// Only the variable name and provenance are recorded; values are never logged.
///
/// ```
/// use ouro_render::env::{EnvOverride, EnvOverrideSource};
///
/// let ov = EnvOverride {
///     name: "WGPU_POWER_PREF",
///     source: EnvOverrideSource::User,
/// };
/// assert_eq!(ov.name, "WGPU_POWER_PREF");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EnvOverride {
    /// Environment variable name from [`WATCHED_ENV_VARS`].
    pub name: &'static str,
    /// Provenance determining log severity (`WARN` vs `INFO`).
    pub source: EnvOverrideSource,
}

/// Scan the current process environment for [`WATCHED_ENV_VARS`].
///
/// ```
/// let _overrides = ouro_render::env::detect_env_overrides();
/// ```
#[must_use]
pub fn detect_env_overrides() -> Vec<EnvOverride> {
    detect_env_overrides_from(std::process::id(), |key| std::env::var(key).ok())
}

/// Scan a custom environment lookup for [`WATCHED_ENV_VARS`] using `pid` to validate
/// `OURO_INIT_REEXEC`.
///
/// ```
/// use ouro_render::env::{EnvOverrideSource, detect_env_overrides_from};
///
/// let found = detect_env_overrides_from(42, |k| {
///     (k == "DRI_PRIME").then(|| "1".to_owned())
/// });
/// assert_eq!(found.len(), 1);
/// assert_eq!(found[0].source, EnvOverrideSource::User);
/// ```
#[must_use]
pub fn detect_env_overrides_from<F>(pid: u32, mut lookup: F) -> Vec<EnvOverride>
where
    F: FnMut(&str) -> Option<String>,
{
    let launcher_raw = lookup(LAUNCH_MARKER);
    let launcher_vars = parse_launch_marker(launcher_raw.as_deref());

    let reexec_matches = lookup(REEXEC_MARKER)
        .and_then(|v| v.parse::<u32>().ok())
        .is_some_and(|marker_pid| marker_pid == pid);

    let mut found = Vec::new();
    for &var in WATCHED_ENV_VARS {
        if lookup(var).is_some() {
            let source = if launcher_vars.contains(var) {
                EnvOverrideSource::Launcher
            } else if reexec_matches && var == "VK_LOADER_LAYERS_DISABLE" {
                EnvOverrideSource::InitReexec
            } else {
                EnvOverrideSource::User
            };
            found.push(EnvOverride { name: var, source });
        }
    }
    found
}

fn parse_launch_marker(raw: Option<&str>) -> HashSet<&str> {
    let Some(raw) = raw else {
        return HashSet::new();
    };
    let Some((gen_str, names)) = raw.split_once(':') else {
        return HashSet::new();
    };
    if gen_str.parse::<u64>().is_err() {
        return HashSet::new();
    }
    names
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect()
}

/// Emit structured tracing records for every detected override along with the effective
/// adapter preference (`WARN` for user overrides, `INFO` for launcher or `main_init!` re-exec).
///
/// ```
/// use ouro_render::config::AdapterPreference;
/// use ouro_render::env::{EnvOverride, EnvOverrideSource, log_env_overrides};
///
/// let overrides = [EnvOverride {
///     name: "WGPU_POWER_PREF",
///     source: EnvOverrideSource::User,
/// }];
/// log_env_overrides(&overrides, AdapterPreference::Discrete);
/// ```
pub fn log_env_overrides(overrides: &[EnvOverride], adapter: AdapterPreference) {
    let adapter_name = adapter.as_str();
    for ov in overrides {
        match ov.source {
            EnvOverrideSource::User => {
                tracing::warn!(
                    env = ov.name,
                    adapter = adapter_name,
                    "render environment override active"
                );
            }
            EnvOverrideSource::Launcher => {
                tracing::info!(
                    env = ov.name,
                    adapter = adapter_name,
                    source = ov.source.as_str(),
                    "render environment override set by launcher"
                );
            }
            EnvOverrideSource::InitReexec => {
                tracing::info!(
                    env = ov.name,
                    adapter = adapter_name,
                    source = ov.source.as_str(),
                    "render environment override set by main_init re-exec"
                );
            }
        }
    }
}
