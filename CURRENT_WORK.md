# OuroRender: current work

State: **CORE-001 Slices 1–5 complete** (Slices 1–4 merged on `main` via PRs #8–#11; Slice 5 `#6` implemented on `feature/6-render-slice5`, pending independent review).

## Completed Slices

- **Slice 1 (#2, PR #8):** Data-only contract (`LookId`, `register_looks!`, `RenderConfig` `render.*`, env detection, GPU-free `status`/`cli`).
- **Slice 2 (#3, PR #9):** `GlassScene`, `GlassSurface`, `BackdropSlot`, material mapping, quad `solid` fallback, `tests/coverage.rs`.
- **Slice 3 (#4, PR #10):** `OuroPipeline` / `GlassPrimitive` `iced_wgpu` bridge, `LiquidGlass`, WGSL normalise pass, `standalone` Vulkan helper.
- **Slice 4 (#5, PR #11):** GPU error policy, `FrameCheck`, look-validation frame, synthetic-backdrop `prewarm`, `R75-3` backdrop recovery, `fault-injection` 13a–13g.
- **Slice 5 (#6, `feature/6-render-slice5`):** `LifecyclePolicy` / `SurfaceLifecycle` eviction (`release_unused_after_s`, `keep_hidden_state`), 16-entry `GpuTimingRing` (`TIMESTAMP_QUERY_INSIDE_ENCODERS`, `render.gpu_timing`), `alloc-tests` zero-alloc suite (`tests/slice5_alloc.rs`), RTX 3090 soak/P0 budgets/VRAM/1..64 stress (`tests/slice5_gpu_budgets_and_soak.rs`), `docs/wiki/render-bench.md`, `scripts/check-render-upstream.sh`.
