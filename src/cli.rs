//! GPU-free CLI entrypoints for `ouro render status` and `ouro render look <id>`
//! (`CORE-001` §"CLI part", `CORE-003` command table).

use crate::config::RenderConfig;
use crate::env::detect_env_overrides_from;
use crate::error::RenderError;
use crate::looks::LookId;
use crate::status::{RenderStatus, Section};
use ouro_config::{ConflictPolicy, Edit, EditOp, KeyPath, Store, WritableLayer, WriteMode};
use ouro_runtime::FaultError;
use ouro_runtime::gpu_faults::{self, FaultStatus};
use std::io::Write;

/// Subcommands handled by `ouro-render` inside `ouro-cli`.
///
/// ```
/// use ouro_render::cli::Command;
///
/// let cmd = Command::Look { id: "solid" };
/// matches!(cmd, Command::Look { id: "solid" });
/// ```
#[derive(Clone, Copy, Debug)]
pub enum Command<'a> {
    /// Print configured/effective looks, safe mode, env overrides, and extra sections.
    Status {
        /// Additional plain-text sections (e.g. `ouro_gpu::cli` GPU summary).
        extra_sections: &'a [Section],
    },
    /// Validate `<id>` against [`LookId`] and persist `render.look` via `ouro-config` CAS.
    Look {
        /// Requested kebab-case look identifier (`solid` or `liquid-glass`).
        id: &'a str,
    },
}

/// Process exit code returned by [`run`] and [`run_with`].
///
/// ```
/// use ouro_render::cli::ExitCode;
///
/// assert_eq!(ExitCode::SUCCESS.code(), 0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExitCode(u8);

impl ExitCode {
    /// Command completed successfully (`0`).
    pub const SUCCESS: Self = Self(0);

    /// Numeric process exit status.
    #[must_use]
    pub const fn code(self) -> u8 {
        self.0
    }
}

/// Execute a render CLI [`Command`] using the live process environment and
/// [`ouro_runtime::gpu_faults::status`].
///
/// Creates no GPU device and performs no D-Bus calls.
///
/// ```no_run
/// use ouro_config::{ConfigDirs, OpenOptions, Registry, Store};
/// use ouro_render::cli::{Command, run};
/// use ouro_render::config::RenderConfig;
///
/// let registry = Registry::builder().with::<RenderConfig>().build()?;
/// let opts = OpenOptions::user(ouro_config::app_name!("demo"), ConfigDirs::from_env());
/// let (mut store, _) = Store::open(&opts, &registry)?;
/// let mut out = Vec::new();
/// let _code = run(Command::Status { extra_sections: &[] }, &mut store, &mut out)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn run(
    command: Command<'_>,
    store: &mut Store,
    out: &mut dyn Write,
) -> Result<ExitCode, RenderError> {
    run_with(
        command,
        store,
        gpu_faults::status(),
        |key| std::env::var(key).ok(),
        std::process::id(),
        out,
    )
}

/// Execute a render CLI [`Command`] with injected fault status, environment lookup, and PID
/// (hermetic entrypoint for tests and `ouro-cli`).
///
/// ```
/// use ouro_config::{ConfigDirs, OpenOptions, Registry, Store};
/// use ouro_render::cli::{Command, ExitCode, run_with};
/// use ouro_render::config::RenderConfig;
/// use ouro_runtime::gpu_faults::FaultStatus;
///
/// let dir = std::env::temp_dir().join(format!("ouro-render-doc-{}", std::process::id()));
/// let _ = std::fs::remove_dir_all(&dir);
/// std::fs::create_dir_all(dir.join("config/ouro"))?;
/// let registry = Registry::builder().with::<RenderConfig>().build()?;
/// let opts = OpenOptions::user(ouro_config::app_name!("doc"), ConfigDirs::under(&dir));
/// let (mut store, _) = Store::open(&opts, &registry)?;
/// let mut out = Vec::new();
/// let code = run_with(
///     Command::Status { extra_sections: &[] },
///     &mut store,
///     Ok(FaultStatus { recent: 0, safe_mode: false }),
///     |_| None,
///     1,
///     &mut out,
/// )?;
/// assert_eq!(code, ExitCode::SUCCESS);
/// let _ = std::fs::remove_dir_all(&dir);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn run_with<F>(
    command: Command<'_>,
    store: &mut Store,
    faults: Result<FaultStatus, FaultError>,
    env_lookup: F,
    pid: u32,
    out: &mut dyn Write,
) -> Result<ExitCode, RenderError>
where
    F: FnMut(&str) -> Option<String>,
{
    match command {
        Command::Status { extra_sections } => {
            let cfg = store.get::<RenderConfig>()?;
            let overrides = detect_env_overrides_from(pid, env_lookup);
            let status = RenderStatus::collect(&cfg, faults, overrides, extra_sections.to_vec());
            out.write_all(status.format_text().as_bytes())?;
            Ok(ExitCode::SUCCESS)
        }
        Command::Look { id } => {
            let look: LookId = id.parse()?;
            let key = KeyPath::parse("render.look")?;
            let edit = Edit {
                key: &key,
                op: EditOp::Set(look.as_str()),
            };
            let _outcome = store.apply(
                WritableLayer::User,
                &[edit],
                WriteMode::Write,
                ConflictPolicy::Report,
            )?;
            writeln!(out, "render.look = {}", look.as_str())?;
            Ok(ExitCode::SUCCESS)
        }
    }
}
