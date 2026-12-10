//! Integration tests for `register_looks!`, `API_VERSION`, `PowerPreference`/`PresentMode`
//! mapping, and the `render.*` config namespace (CORE-001 + CORE-002 keys per R3-3).

use ouro_config::{ConfigDirs, OpenOptions, Registry, Section, Store};
use ouro_render::config::{
    AdapterPreference, GpuTimingMode, PlanAdapter, PowerPreference, PresentMode, RenderConfig,
    SwitchVisiblePolicy,
};
use ouro_render::looks::{API_VERSION, ApiVersion, LookId};
use ouro_theme::SurfaceRole;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_config_root(label: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "ouro-render-test-{}-{}-{}",
        label,
        std::process::id(),
        id
    ));
    drop(std::fs::remove_dir_all(&dir));
    std::fs::create_dir_all(dir.join("config/ouro/presets")).expect("create config dir");
    std::fs::write(dir.join("config/ouro/presets/moinstech.toml"), "").expect("write preset");
    dir
}

fn open_render_toml(toml_body: &str) -> (RenderConfig, Vec<ouro_config::ConfigWarning>) {
    let root = temp_config_root("cfg");
    std::fs::write(root.join("config/ouro/config.toml"), toml_body).expect("write config.toml");
    let registry = Registry::builder()
        .with::<RenderConfig>()
        .build()
        .expect("build registry");
    let opts = OpenOptions::user(
        ouro_config::app_name!("render-test"),
        ConfigDirs::under(&root),
    );
    let (store, warnings) = Store::open(&opts, &registry).expect("open store");
    let cfg = (*store.get::<RenderConfig>().expect("get render config")).clone();
    drop(std::fs::remove_dir_all(&root));
    (cfg, warnings)
}

#[test]
fn api_version_is_v1_0() {
    const _: () = assert!(API_VERSION.major == 1 && API_VERSION.minor == 0);
    assert_eq!(API_VERSION, ApiVersion { major: 1, minor: 0 });
    assert_eq!(API_VERSION.to_string(), "1.0");
}

#[test]
fn register_looks_builtin_ids_and_serde_roundtrip() {
    assert_eq!(LookId::ALL, &[LookId::Solid, LookId::LiquidGlass]);
    assert_eq!(LookId::Solid.as_str(), "solid");
    assert_eq!(LookId::LiquidGlass.as_str(), "liquid-glass");
    assert_eq!(LookId::Solid.to_string(), "solid");
    assert_eq!(LookId::LiquidGlass.to_string(), "liquid-glass");
    assert!(!LookId::Solid.is_gpu());
    assert!(LookId::LiquidGlass.is_gpu());

    assert_eq!(LookId::from_name("solid"), Some(LookId::Solid));
    assert_eq!(LookId::from_name("liquid-glass"), Some(LookId::LiquidGlass));
    assert_eq!(LookId::from_name("liquid_glass"), None);
    assert_eq!(LookId::from_name("inherit"), None);
    assert_eq!(LookId::from_name(""), None);

    assert_eq!(
        "solid".parse::<LookId>().expect("parse solid"),
        LookId::Solid
    );
    assert_eq!(
        "liquid-glass"
            .parse::<LookId>()
            .expect("parse liquid-glass"),
        LookId::LiquidGlass
    );
    assert!("inherit".parse::<LookId>().is_err());

    // Kebab-case serde round trip via TOML config.
    let (cfg, warnings) = open_render_toml("[render]\nlook = \"solid\"\n");
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert_eq!(*cfg.look(), LookId::Solid);

    let (cfg2, warnings2) = open_render_toml("[render]\nlook = \"liquid-glass\"\n");
    assert!(warnings2.is_empty(), "unexpected warnings: {warnings2:?}");
    assert_eq!(*cfg2.look(), LookId::LiquidGlass);
}

#[test]
fn custom_register_looks_macro_expansion() {
    mod custom {
        ouro_render::register_looks! {
            /// Custom test look enum.
            pub enum TestLook {
                /// Flat fallback.
                Flat = "flat" => quads(flat::draw),
                /// Frosted glass.
                FrostedGlass = "frosted-glass" => gpu(frosted::Frosted),
            }
        }
    }
    assert_eq!(
        custom::TestLook::ALL,
        &[custom::TestLook::Flat, custom::TestLook::FrostedGlass]
    );
    assert_eq!(custom::TestLook::Flat.as_str(), "flat");
    assert_eq!(custom::TestLook::FrostedGlass.as_str(), "frosted-glass");
    assert!(!custom::TestLook::Flat.is_gpu());
    assert!(custom::TestLook::FrostedGlass.is_gpu());
    assert_eq!(
        custom::TestLook::from_name("frosted-glass"),
        Some(custom::TestLook::FrostedGlass)
    );
}

#[test]
fn adapter_and_vsync_mapping_to_power_preference_and_present_mode() {
    assert_eq!(
        AdapterPreference::Discrete.to_power_preference(),
        PowerPreference::HighPerformance
    );
    assert_eq!(
        AdapterPreference::Integrated.to_power_preference(),
        PowerPreference::LowPower
    );
    assert_eq!(
        AdapterPreference::Auto.to_power_preference(),
        PowerPreference::None
    );

    assert_eq!(
        PlanAdapter::Discrete.to_power_preference(),
        PowerPreference::HighPerformance
    );
    assert_eq!(
        PlanAdapter::Integrated.to_power_preference(),
        PowerPreference::LowPower
    );

    assert_eq!(PresentMode::from_vsync(true), PresentMode::AutoVsync);
    assert_eq!(PresentMode::from_vsync(false), PresentMode::AutoNoVsync);

    let cfg = RenderConfig::default();
    assert_eq!(cfg.power_preference(), PowerPreference::HighPerformance);
    assert_eq!(cfg.present_mode(), PresentMode::AutoVsync);
}

#[test]
fn render_config_defaults_match_core_001_and_core_002() {
    assert_eq!(RenderConfig::NAMESPACE, "render");
    assert_eq!(RenderConfig::VERSION, 1);

    let cfg = RenderConfig::default();
    // CORE-001 keys
    assert_eq!(*cfg.look(), LookId::LiquidGlass);
    assert!(cfg.surfaces().is_empty());
    assert_eq!(*cfg.adapter(), AdapterPreference::Discrete);
    assert!(*cfg.vsync());
    assert_eq!(*cfg.max_fps(), 0);
    assert_eq!(*cfg.release_unused_after_s(), 30);
    assert!(*cfg.keep_hidden_state());
    assert!(*cfg.prewarm());
    assert_eq!(*cfg.gpu_timing(), GpuTimingMode::Off);
    assert_eq!(*cfg.retry().device_request(), 1);
    assert_eq!(*cfg.retry().prewarm(), 1);
    assert_eq!(*cfg.retry().look_oom(), 3);
    assert!(*cfg.liquid_glass().glass_on_glass());
    assert_eq!(*cfg.liquid_glass().light_angle_deg(), None);

    // CORE-002 keys hosted in render.* (R3-3)
    assert!(*cfg.auto_switch());
    assert_eq!(*cfg.adapter_by_plan().performance(), PlanAdapter::Discrete);
    assert_eq!(*cfg.adapter_by_plan().balanced(), PlanAdapter::Integrated);
    assert_eq!(
        *cfg.adapter_by_plan().power_saver(),
        PlanAdapter::Integrated
    );
    assert!(!*cfg.auto_switch_on_ac());
    assert_eq!(*cfg.switch_debounce_ms(), 1500);
    assert_eq!(*cfg.switch_visible(), SwitchVisiblePolicy::Defer);
    assert_eq!(*cfg.switch_defer_max_s(), 600);
    assert!(*cfg.gpu().require_rtd3());
    assert_eq!(cfg.gpu().icd_select().integrated(), "auto");
    assert_eq!(cfg.gpu().icd_select().discrete(), "nvidia_icd*");
    assert!(cfg.gpu().external_units().is_empty());
    assert_eq!(*cfg.gpu().retry().other_gpu(), 1);
    assert_eq!(*cfg.gpu().retry().relaunch(), 1);
}

#[test]
fn surface_look_absent_inherits_and_rejects_inherit_literal_and_unknown_roles() {
    let (cfg, warnings) = open_render_toml(
        "[render]\nlook = \"liquid-glass\"\n\n[render.surfaces.tooltip]\nlook = \"solid\"\n",
    );
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert_eq!(cfg.look_for_surface(None), LookId::LiquidGlass);
    assert_eq!(
        cfg.look_for_surface(Some(SurfaceRole::Panel)),
        LookId::LiquidGlass
    );
    assert_eq!(
        cfg.look_for_surface(Some(SurfaceRole::Tooltip)),
        LookId::Solid
    );

    // The literal string "inherit" MUST be rejected.
    let (cfg_bad, warnings_bad) = open_render_toml("[render.surfaces.panel]\nlook = \"inherit\"\n");
    assert!(
        !warnings_bad.is_empty(),
        "expected warning rejecting \"inherit\" on render.surfaces.panel.look"
    );
    assert_eq!(
        cfg_bad
            .surfaces()
            .get(SurfaceRole::Panel)
            .and_then(|s| *s.look()),
        None
    );

    // Unknown surface role (e.g. "tile", which is a GlassRole, not a SurfaceRole) MUST be rejected.
    let (_cfg_role, warnings_role) = open_render_toml("[render.surfaces.tile]\nlook = \"solid\"\n");
    assert!(
        !warnings_role.is_empty(),
        "expected warning rejecting unknown SurfaceRole \"tile\""
    );
}

#[test]
fn render_config_range_bounds_accept_valid_and_reject_out_of_range() {
    let valid_toml = r#"
[render]
look = "solid"
adapter = "integrated"
vsync = false
max_fps = 30
release_unused_after_s = 3600
keep_hidden_state = false
prewarm = false
gpu_timing = "sampled"
auto_switch = false
auto_switch_on_ac = true
switch_debounce_ms = 60000
switch_visible = "relaunch"
switch_defer_max_s = 10

[render.retry]
device_request = 5
prewarm = 5
look_oom = 10

[render.liquid_glass]
glass_on_glass = false
light_angle_deg = 0.0

[render.adapter_by_plan]
performance = "integrated"
balanced = "discrete"
power_saver = "discrete"

[render.gpu]
require_rtd3 = false
external_units = ["ironbar.service"]

[render.gpu.icd_select]
integrated = "radeon_icd*"
discrete = "nvidia_icd*"

[render.gpu.retry]
other_gpu = 3
relaunch = 5
"#;
    let (cfg, warnings) = open_render_toml(valid_toml);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert_eq!(*cfg.max_fps(), 30);
    assert_eq!(*cfg.release_unused_after_s(), 3600);
    assert_eq!(*cfg.gpu_timing(), GpuTimingMode::Sampled);
    assert_eq!(*cfg.retry().device_request(), 5);
    assert_eq!(*cfg.retry().look_oom(), 10);
    assert_eq!(*cfg.liquid_glass().light_angle_deg(), Some(0.0));
    assert_eq!(*cfg.switch_debounce_ms(), 60_000);
    assert_eq!(*cfg.switch_visible(), SwitchVisiblePolicy::Relaunch);
    assert_eq!(*cfg.switch_defer_max_s(), 10);
    assert_eq!(cfg.gpu().external_units(), &["ironbar.service"]);
    assert_eq!(*cfg.gpu().retry().other_gpu(), 3);
    assert_eq!(*cfg.gpu().retry().relaunch(), 5);

    let invalid_cases = [
        ("[render]\nmax_fps = 15\n", "max_fps below 30"),
        ("[render]\nmax_fps = 481\n", "max_fps above 480"),
        (
            "[render]\nrelease_unused_after_s = 3601\n",
            "release_unused_after_s above 3600",
        ),
        (
            "[render.retry]\ndevice_request = 6\n",
            "retry.device_request above 5",
        ),
        ("[render.retry]\nprewarm = 6\n", "retry.prewarm above 5"),
        ("[render.retry]\nlook_oom = 11\n", "retry.look_oom above 10"),
        (
            "[render.liquid_glass]\nlight_angle_deg = -1.0\n",
            "light_angle_deg negative",
        ),
        (
            "[render.liquid_glass]\nlight_angle_deg = 360.0\n",
            "light_angle_deg == 360.0",
        ),
        (
            "[render]\nswitch_debounce_ms = 60001\n",
            "switch_debounce_ms above 60000",
        ),
        (
            "[render]\nswitch_defer_max_s = 9\n",
            "switch_defer_max_s below 10",
        ),
        (
            "[render]\nswitch_defer_max_s = 86401\n",
            "switch_defer_max_s above 86400",
        ),
        (
            "[render.gpu.retry]\nother_gpu = 4\n",
            "gpu.retry.other_gpu above 3",
        ),
        (
            "[render.gpu.retry]\nrelaunch = 6\n",
            "gpu.retry.relaunch above 5",
        ),
        (
            "[render.gpu.icd_select]\nintegrated = \"\"\n",
            "empty icd_select.integrated",
        ),
        (
            "[render.gpu.icd_select]\ndiscrete = \"\"\n",
            "empty icd_select.discrete",
        ),
    ];

    for (toml_str, label) in invalid_cases {
        let (_cfg, warnings) = open_render_toml(toml_str);
        assert!(
            !warnings.is_empty(),
            "expected validation warning for invalid case: {label}"
        );
    }
}

#[test]
fn register_looks_macro_is_hygienic_when_prelude_types_are_shadowed() {
    mod shadowed {
        #[allow(dead_code)]
        struct Option;
        #[allow(dead_code)]
        struct Some;
        #[allow(dead_code)]
        struct None;
        #[allow(dead_code)]
        struct Result;

        ouro_render::register_looks! {
            /// Shadowed prelude look enum.
            pub enum ShadowedLook {
                /// Solid fallback.
                Solid = "solid" => quads(solid::draw),
            }
        }
    }

    assert_eq!(
        shadowed::ShadowedLook::from_name("solid"),
        std::option::Option::Some(shadowed::ShadowedLook::Solid)
    );
    assert_eq!(
        "solid"
            .parse::<shadowed::ShadowedLook>()
            .expect("parse shadowed look"),
        shadowed::ShadowedLook::Solid
    );
}

#[cfg(feature = "schema")]
#[test]
fn render_config_schema_json_form_model_and_retry_maximums() {
    use ouro_config::__private::schemars::JsonSchema as _;

    assert_eq!(LookId::schema_id(), "ouro_render::looks::LookId");

    let registry = Registry::builder()
        .with::<RenderConfig>()
        .build()
        .expect("build registry");
    let doc = ouro_config::schema_json(&registry, Some(&["render"]));
    assert_eq!(doc["$schema"], "http://json-schema.org/draft-07/schema#");

    let retry_props = &doc["definitions"]["RenderRetryConfig"]["properties"];
    assert_eq!(retry_props["device_request"]["maximum"], 5);
    assert_eq!(retry_props["prewarm"]["maximum"], 5);
    assert_eq!(retry_props["look_oom"]["maximum"], 10);

    let gpu_retry_props = &doc["definitions"]["GpuRetryConfig"]["properties"];
    assert_eq!(gpu_retry_props["other_gpu"]["maximum"], 3);
    assert_eq!(gpu_retry_props["relaunch"]["maximum"], 5);

    let root = temp_config_root("schema");
    let opts = OpenOptions::user(
        ouro_config::app_name!("render-schema"),
        ConfigDirs::under(&root),
    );
    let (store, warnings) = Store::open(&opts, &registry).expect("open store");
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let model = ouro_config::form_model(&store, "render").expect("form_model render");
    assert!(
        !model.fields.is_empty(),
        "expected non-empty render form model"
    );
    drop(std::fs::remove_dir_all(&root));
}
