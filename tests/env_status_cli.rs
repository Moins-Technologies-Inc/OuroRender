//! Integration tests for `RenderError`/`GpuError`, env-override detection table,
//! and GPU-free `ouro_render::status` / `ouro_render::cli`.

use ouro_config::{ConfigDirs, OpenOptions, Registry, Store};
use ouro_render::cli::{Command, ExitCode, run_with};
use ouro_render::config::{AdapterPreference, RenderConfig};
use ouro_render::env::{
    EnvOverrideSource, WATCHED_ENV_VARS, detect_env_overrides_from, log_env_overrides,
};
use ouro_render::error::{GpuError, GpuErrorKind, RenderError, RenderErrorKind};
use ouro_render::looks::LookId;
use ouro_render::status::{RenderStatus, Section};
use ouro_runtime::child_env::{LAUNCH_MARKER, REEXEC_MARKER};
use ouro_runtime::gpu_faults::FaultStatus;
use std::collections::HashMap;
use std::error::Error as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_config_root(label: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "ouro-render-cli-{}-{}-{}",
        label,
        std::process::id(),
        id
    ));
    drop(std::fs::remove_dir_all(&dir));
    std::fs::create_dir_all(dir.join("config/ouro")).expect("create config dir");
    dir
}

#[derive(Clone, Debug)]
struct CapturedEvent {
    level: Level,
    fields: HashMap<String, String>,
}

#[derive(Default)]
struct FieldRecorder {
    fields: HashMap<String, String>,
}

impl Visit for FieldRecorder {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.fields
            .insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.fields
            .insert(field.name().to_owned(), value.to_owned());
    }
}

struct CaptureSubscriber {
    events: Arc<Mutex<Vec<CapturedEvent>>>,
}

impl Subscriber for CaptureSubscriber {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut recorder = FieldRecorder::default();
        event.record(&mut recorder);
        self.events
            .lock()
            .expect("lock events")
            .push(CapturedEvent {
                level: *event.metadata().level(),
                fields: recorder.fields,
            });
    }

    fn enter(&self, _span: &Id) {}
    fn exit(&self, _span: &Id) {}
}

#[test]
fn error_types_carry_trace_kind_and_source() {
    let gpu_err = GpuError::out_of_memory("allocation failed");
    assert_eq!(gpu_err.kind(), GpuErrorKind::OutOfMemory);
    assert_eq!(gpu_err.message(), "allocation failed");
    assert!(!format!("{:?}", gpu_err.trace()).is_empty());

    let render_err = RenderError::from(gpu_err);
    assert_eq!(render_err.kind(), RenderErrorKind::GpuOutOfMemory);
    assert!(render_err.source().is_some());
    assert!(!format!("{:?}", render_err.trace()).is_empty());

    let poisoned = RenderError::poisoned("backdrop_slot");
    assert_eq!(poisoned.kind(), RenderErrorKind::Poisoned);
    assert!(poisoned.to_string().contains("backdrop_slot"));
}

#[test]
fn env_override_table_covers_all_14_vars_and_logs_warn_when_user_set() {
    assert_eq!(WATCHED_ENV_VARS.len(), 14);
    for &var in WATCHED_ENV_VARS {
        let found =
            detect_env_overrides_from(4242, |k| if k == var { Some("1".to_owned()) } else { None });
        assert_eq!(found.len(), 1, "expected 1 override for {var}");
        assert_eq!(found[0].name, var);
        assert_eq!(found[0].source, EnvOverrideSource::User);

        let events = Arc::new(Mutex::new(Vec::new()));
        let sub = CaptureSubscriber {
            events: Arc::clone(&events),
        };
        tracing::subscriber::with_default(sub, || {
            log_env_overrides(&found, AdapterPreference::Discrete);
        });
        let captured = events.lock().expect("lock");
        assert_eq!(captured.len(), 1, "expected 1 log event for {var}");
        assert_eq!(captured[0].level, Level::WARN, "expected WARN for {var}");
        assert_eq!(captured[0].fields.get("env").map(String::as_str), Some(var));
        assert_eq!(
            captured[0].fields.get("adapter").map(String::as_str),
            Some("discrete")
        );
    }
}

#[test]
fn env_override_marker_and_matching_reexec_log_info_while_foreign_logs_warn() {
    let found = detect_env_overrides_from(4242, |k| match k {
        k if k == LAUNCH_MARKER => Some("7:VK_LOADER_DRIVERS_SELECT,DRI_PRIME".to_owned()),
        "VK_LOADER_DRIVERS_SELECT" => Some("intel_icd*".to_owned()),
        "WGPU_POWER_PREF" => Some("high".to_owned()),
        _ => None,
    });
    assert_eq!(found.len(), 2);
    let vk = found
        .iter()
        .find(|o| o.name == "VK_LOADER_DRIVERS_SELECT")
        .expect("vk override");
    let wgpu = found
        .iter()
        .find(|o| o.name == "WGPU_POWER_PREF")
        .expect("wgpu override");
    assert_eq!(vk.source, EnvOverrideSource::Launcher);
    assert_eq!(wgpu.source, EnvOverrideSource::User);

    let events = Arc::new(Mutex::new(Vec::new()));
    let sub = CaptureSubscriber {
        events: Arc::clone(&events),
    };
    tracing::subscriber::with_default(sub, || {
        log_env_overrides(&found, AdapterPreference::Integrated);
    });
    let captured = events.lock().expect("lock");
    assert_eq!(captured.len(), 2);
    let vk_ev = captured
        .iter()
        .find(|e| e.fields.get("env").map(String::as_str) == Some("VK_LOADER_DRIVERS_SELECT"))
        .expect("vk event");
    let wgpu_ev = captured
        .iter()
        .find(|e| e.fields.get("env").map(String::as_str) == Some("WGPU_POWER_PREF"))
        .expect("wgpu event");
    assert_eq!(vk_ev.level, Level::INFO);
    assert_eq!(wgpu_ev.level, Level::WARN);

    let reexec_found = detect_env_overrides_from(4242, |k| match k {
        k if k == REEXEC_MARKER => Some("4242".to_owned()),
        "VK_LOADER_LAYERS_DISABLE" => Some("VK_LAYER_LUNARG_api_dump".to_owned()),
        _ => None,
    });
    assert_eq!(reexec_found.len(), 1);
    assert_eq!(reexec_found[0].source, EnvOverrideSource::InitReexec);

    let stale_found = detect_env_overrides_from(4242, |k| match k {
        k if k == REEXEC_MARKER => Some("9999".to_owned()),
        "VK_LOADER_LAYERS_DISABLE" => Some("VK_LAYER_LUNARG_api_dump".to_owned()),
        _ => None,
    });
    assert_eq!(stale_found.len(), 1);
    assert_eq!(stale_found[0].source, EnvOverrideSource::User);
}

#[test]
fn render_status_safe_mode_forces_effective_solid_and_renders_extra_sections() {
    let cfg = RenderConfig::default();
    let faults = FaultStatus {
        recent: 3,
        safe_mode: true,
    };
    let gpu_section = Section::new("GPU").row("decision", "integrated");
    let status = RenderStatus::collect(&cfg, Ok(faults), Vec::new(), vec![gpu_section]);

    assert_eq!(status.look, LookId::LiquidGlass);
    assert_eq!(status.effective_look, LookId::Solid);
    assert!(status.safe_mode.active);
    assert!(status.surfaces.iter().all(|s| s.effective == LookId::Solid));

    let text = status.format_text();
    assert!(text.contains("safe_mode: active (3 recent faults)"));
    assert!(text.contains("effective_look: solid"));
    assert!(text.contains("[GPU]"));
    assert!(text.contains("decision: integrated"));
}

#[test]
fn cli_render_status_and_look_validate_and_persist_without_gpu_or_dbus() {
    let root = temp_config_root("cli");
    let registry = Registry::builder()
        .with::<RenderConfig>()
        .build()
        .expect("registry");
    let opts = OpenOptions::user(
        ouro_config::app_name!("render-cli"),
        ConfigDirs::under(&root),
    );
    let (mut store, _warnings) = Store::open(&opts, &registry).expect("open store");

    let mock_gpu = vec![Section::new("GPU").row("decision", "discrete")];
    let mut out = Vec::new();
    let code = run_with(
        Command::Status {
            extra_sections: &mock_gpu,
        },
        &mut store,
        Ok(FaultStatus {
            recent: 0,
            safe_mode: false,
        }),
        |_| None,
        1234,
        &mut out,
    )
    .expect("run status");
    assert_eq!(code, ExitCode::SUCCESS);
    let rendered = String::from_utf8(out).expect("utf8");
    assert!(rendered.contains("look: liquid-glass"));
    assert!(rendered.contains("decision: discrete"));

    let mut out2 = Vec::new();
    let code2 = run_with(
        Command::Look { id: "solid" },
        &mut store,
        Ok(FaultStatus {
            recent: 0,
            safe_mode: false,
        }),
        |_| None,
        1234,
        &mut out2,
    )
    .expect("run look solid");
    assert_eq!(code2, ExitCode::SUCCESS);
    assert_eq!(
        *store.get::<RenderConfig>().expect("get").look(),
        LookId::Solid
    );

    let mut out3 = Vec::new();
    let err = run_with(
        Command::Look { id: "inherit" },
        &mut store,
        Ok(FaultStatus {
            recent: 0,
            safe_mode: false,
        }),
        |_| None,
        1234,
        &mut out3,
    )
    .expect_err("inherit must fail");
    assert_eq!(err.kind(), RenderErrorKind::UnknownLook);
    assert_eq!(
        *store.get::<RenderConfig>().expect("get").look(),
        LookId::Solid
    );

    drop(std::fs::remove_dir_all(&root));
}

#[test]
fn env_override_reexec_only_classifies_vk_loader_layers_disable_not_foreign_vars() {
    let found = detect_env_overrides_from(4242, |k| match k {
        k if k == LAUNCH_MARKER => Some("7:VK_LOADER_DRIVERS_SELECT".to_owned()),
        k if k == REEXEC_MARKER => Some("4242".to_owned()),
        "VK_LOADER_DRIVERS_SELECT" => Some("intel_icd*".to_owned()),
        "VK_LOADER_LAYERS_DISABLE" => Some("VK_LAYER_LUNARG_api_dump".to_owned()),
        "WGPU_POWER_PREF" => Some("high".to_owned()),
        "ICED_PRESENT_MODE" => Some("immediate".to_owned()),
        _ => None,
    });
    assert_eq!(found.len(), 4);

    let source_of = |name: &str| {
        found
            .iter()
            .find(|o| o.name == name)
            .map(|o| o.source)
            .expect("expected override")
    };
    assert_eq!(
        source_of("VK_LOADER_DRIVERS_SELECT"),
        EnvOverrideSource::Launcher
    );
    assert_eq!(
        source_of("VK_LOADER_LAYERS_DISABLE"),
        EnvOverrideSource::InitReexec
    );
    assert_eq!(source_of("WGPU_POWER_PREF"), EnvOverrideSource::User);
    assert_eq!(source_of("ICED_PRESENT_MODE"), EnvOverrideSource::User);

    let events = Arc::new(Mutex::new(Vec::new()));
    let sub = CaptureSubscriber {
        events: Arc::clone(&events),
    };
    tracing::subscriber::with_default(sub, || {
        log_env_overrides(&found, AdapterPreference::Integrated);
    });
    let captured = events.lock().expect("lock");
    assert_eq!(captured.len(), 4);
    let level_of = |name: &str| {
        captured
            .iter()
            .find(|e| e.fields.get("env").map(String::as_str) == Some(name))
            .map(|e| e.level)
            .expect("expected event")
    };
    assert_eq!(level_of("VK_LOADER_DRIVERS_SELECT"), Level::INFO);
    assert_eq!(level_of("VK_LOADER_LAYERS_DISABLE"), Level::INFO);
    assert_eq!(level_of("WGPU_POWER_PREF"), Level::WARN);
    assert_eq!(level_of("ICED_PRESENT_MODE"), Level::WARN);
}
