# `ouro-render` Feature Matrix

Status values: `Planned`, `In progress`, `Review`, `Done`. Plan: [CORE-001-render-adapter.md](https://github.com/Moins-Technologies-Inc/OuroHub/blob/main/plans/ouro-core/CORE-001-render-adapter.md).

| ID | Feature | Plan | Status |
|---|---|---|---|
| CORE-001 (Slice 1, #2) | Data-only contract (`LookId`, `register_looks!`, `RenderConfig` `render.*` namespace, env-override detection, GPU-free `RenderStatus` & `render status`/`render look` CLI) | CORE-001 | Done (merged in PR #8) |
| CORE-001 (Slice 2, #3) | CPU-side `GlassScene` (1:1 `liquid-rust =0.2.6` API coverage), `GlassSurface`, `BackdropSlot` (damage merge, cap 16 -> bbox), `ouro-theme` material mapping, quad `solid` fallback | CORE-001 | Done (merged in PR #9) |
| CORE-001 (Slice 3, #4) | `OuroPipeline` & `GlassPrimitive` `iced_wgpu` bridge, `LiquidGlass` (`GpuLook`), WGSL normalise pass (alpha=1, transform, resample, sRGB `BaseTint`), `standalone` Vulkan helper | CORE-001 | Done (merged in PR #10) |
| CORE-001 (Slice 4, #5) | GPU error policy (`gpu::install_handlers`, `gpu::scoped`, zero-alloc `FrameCheck`, `mark_frame_suspect`, `lost`), look-validation frame, synthetic-backdrop `prewarm`, `R75-3` backdrop invalidation, `fault-injection` | CORE-001 | Done (merged in PR #11) |
| CORE-001 (Slice 5, #6) | Resource lifecycle eviction (`release_unused_after_s`, `keep_hidden_state`), 16-entry `TIMESTAMP_QUERY_INSIDE_ENCODERS` GPU timing ring (`render.gpu_timing`), `alloc-tests` zero-alloc suite, RTX 3090 soak/P0 budgets/VRAM/1..64 stress, `docs/wiki/render-bench.md`, `scripts/check-render-upstream.sh` | CORE-001 | Review (branch `feature/6-render-slice5`) |

## Test Suites

- Hermetic default (`cargo test --offline --locked`): `tests/looks_and_config.rs`, `tests/env_status_cli.rs`, `tests/slice2_scene_and_material.rs`, `tests/slice2_surface_backdrop_solid.rs`, `tests/coverage.rs`, `tests/slice3_pipeline_and_normalise.rs`, `tests/slice4_gpu_policy_and_recovery.rs`, `tests/slice5_lifecycle_and_timing.rs`.
- Allocation verification (`cargo test --offline --locked --features alloc-tests --test slice5_alloc`): zero-allocation checks for `solid::draw`, `GlassScene`, `FrameCheck::finish` delta, and `liquid-rust =0.2.6` baseline.
- Opt-in GPU (`#[ignore]`, `--features standalone` / `fault-injection`): `tests/slice3_gpu_standalone.rs`, `tests/slice4_gpu_faults.rs`, `tests/slice4_gpu_exit75.rs`, `tests/slice5_gpu_budgets_and_soak.rs`.
