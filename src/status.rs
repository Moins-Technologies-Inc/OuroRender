//! GPU-free status snapshot (`RenderStatus`, `Section`) for `ouro render status` (`CORE-001` CLI part).
//!
//! Creates no GPU device and performs no D-Bus calls; callers such as `ouro-cli` pass
//! `ouro-gpu`'s summary in as [`Section`] rows.

use crate::config::{AdapterPreference, RenderConfig};
use crate::env::EnvOverride;
use crate::looks::LookId;
use ouro_runtime::FaultError;
use ouro_runtime::gpu_faults::FaultStatus;
use ouro_theme::SurfaceRole;

/// Caller-supplied plain-text status section appended to `ouro render status` output.
///
/// Used by `ouro-cli` to include `ouro_gpu::cli`'s GPU decision summary without introducing
/// an `ouro-render -> ouro-gpu` dependency (`CORE-001` §"CLI part").
///
/// ```
/// use ouro_render::status::Section;
///
/// let sec = Section::new("GPU").row("decision", "discrete");
/// assert_eq!(sec.title, "GPU");
/// assert_eq!(sec.rows.len(), 1);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    /// Section heading printed as `[title]`.
    pub title: String,
    /// Ordered `key: value` rows rendered under the section heading.
    pub rows: Vec<(String, String)>,
}

impl Section {
    /// Create an empty status [`Section`] with the given title.
    #[must_use]
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            rows: Vec::new(),
        }
    }

    /// Append a `key: value` row to this section.
    #[must_use]
    pub fn row(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.rows.push((key.into(), value.into()));
        self
    }
}

/// Safe-mode summary derived from `ouro_runtime::gpu_faults::status()`.
///
/// ```
/// use ouro_render::status::SafeModeStatus;
///
/// let sm = SafeModeStatus {
///     active: false,
///     recent_faults: 0,
///     unavailable_reason: None,
/// };
/// assert!(!sm.active);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafeModeStatus {
    /// `true` when recent GPU faults reached the safe-mode threshold, forcing `solid`.
    pub active: bool,
    /// Number of faults inside the sliding window.
    pub recent_faults: u32,
    /// Diagnostic reason if the fault counter file could not be read.
    pub unavailable_reason: Option<String>,
}

/// Effective look status for one window-level [`SurfaceRole`].
///
/// ```
/// use ouro_render::looks::LookId;
/// use ouro_render::status::SurfaceStatus;
/// use ouro_theme::SurfaceRole;
///
/// let st = SurfaceStatus {
///     role: SurfaceRole::Bar,
///     configured: None,
///     effective: LookId::LiquidGlass,
/// };
/// assert_eq!(st.effective, LookId::LiquidGlass);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceStatus {
    /// Window-level surface role.
    pub role: SurfaceRole,
    /// Explicit per-role override (`None` inherits `render.look`).
    pub configured: Option<LookId>,
    /// Effective look after inheritance and safe-mode override.
    pub effective: LookId,
}

/// Pure data snapshot formatted by `ouro render status`.
///
/// ```
/// use ouro_render::config::RenderConfig;
/// use ouro_render::looks::LookId;
/// use ouro_render::status::{RenderStatus, Section};
/// use ouro_runtime::gpu_faults::FaultStatus;
///
/// let cfg = RenderConfig::default();
/// let status = RenderStatus::collect(
///     &cfg,
///     Ok(FaultStatus { recent: 0, safe_mode: false }),
///     Vec::new(),
///     vec![Section::new("GPU").row("decision", "discrete")],
/// );
/// assert_eq!(status.effective_look, LookId::LiquidGlass);
/// assert!(status.format_text().contains("[GPU]"));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderStatus {
    /// Configured default look (`render.look`).
    pub look: LookId,
    /// Effective default look (`LookId::Solid` when safe mode is active).
    pub effective_look: LookId,
    /// Configured adapter preference (`render.adapter`).
    pub adapter: AdapterPreference,
    /// GPU fault counter and safe-mode status.
    pub safe_mode: SafeModeStatus,
    /// Per-surface configured and effective looks across every [`SurfaceRole`].
    pub surfaces: Vec<SurfaceStatus>,
    /// Detected environment overrides from [`crate::env::WATCHED_ENV_VARS`].
    pub env_overrides: Vec<EnvOverride>,
    /// Additional caller-supplied sections (e.g. `ouro-gpu` decision summary).
    pub extra_sections: Vec<Section>,
}

impl RenderStatus {
    /// Assemble a [`RenderStatus`] snapshot from already-loaded config, fault status,
    /// environment overrides, and caller-supplied sections (zero GPU or D-Bus calls).
    #[must_use]
    pub fn collect(
        config: &RenderConfig,
        faults: Result<FaultStatus, FaultError>,
        env_overrides: Vec<EnvOverride>,
        extra_sections: Vec<Section>,
    ) -> Self {
        let safe_mode = match faults {
            Ok(f) => SafeModeStatus {
                active: f.safe_mode,
                recent_faults: f.recent,
                unavailable_reason: None,
            },
            Err(err) => SafeModeStatus {
                active: false,
                recent_faults: 0,
                unavailable_reason: Some(err.to_string()),
            },
        };

        let look = *config.look();
        let effective_look = if safe_mode.active {
            LookId::Solid
        } else {
            look
        };

        let surfaces = SurfaceRole::ALL
            .iter()
            .copied()
            .map(|role| {
                let configured = config.surfaces().get(role).and_then(|s| *s.look());
                let effective = if safe_mode.active {
                    LookId::Solid
                } else {
                    configured.unwrap_or(look)
                };
                SurfaceStatus {
                    role,
                    configured,
                    effective,
                }
            })
            .collect();

        Self {
            look,
            effective_look,
            adapter: *config.adapter(),
            safe_mode,
            surfaces,
            env_overrides,
            extra_sections,
        }
    }

    /// Format this status snapshot as deterministic, human-readable text.
    #[must_use]
    pub fn format_text(&self) -> String {
        let mut lines = Vec::new();
        lines.push(format!("look: {}", self.look));
        lines.push(format!("effective_look: {}", self.effective_look));
        lines.push(format!("adapter: {}", self.adapter));
        if self.safe_mode.active {
            lines.push(format!(
                "safe_mode: active ({} recent faults)",
                self.safe_mode.recent_faults
            ));
        } else if let Some(reason) = &self.safe_mode.unavailable_reason {
            lines.push(format!("safe_mode: unavailable ({reason})"));
        } else {
            lines.push(format!(
                "safe_mode: inactive ({} recent faults)",
                self.safe_mode.recent_faults
            ));
        }

        lines.push(String::from("[surfaces]"));
        for surface in &self.surfaces {
            match surface.configured {
                Some(explicit) => lines.push(format!(
                    "{}: {} (effective: {})",
                    surface.role.name(),
                    explicit,
                    surface.effective
                )),
                None => lines.push(format!(
                    "{}: <inherited> (effective: {})",
                    surface.role.name(),
                    surface.effective
                )),
            }
        }

        if !self.env_overrides.is_empty() {
            lines.push(String::from("[env]"));
            for ov in &self.env_overrides {
                lines.push(format!("{}: {}", ov.name, ov.source.as_str()));
            }
        }

        for section in &self.extra_sections {
            lines.push(format!("[{}]", section.title));
            for (key, value) in &section.rows {
                lines.push(format!("{key}: {value}"));
            }
        }

        let mut out = lines.join("\n");
        out.push('\n');
        out
    }
}
