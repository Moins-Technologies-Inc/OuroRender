# `ouro-render` Benchmarks & RTX 3090 Verification (`CORE-001`)

Recorded offscreen Vulkan measurements on **the workstation** (never touching any live display session).

## Environment & Pins

| Field | Value |
|---|---|
| Host role | The workstation (Linux `x86_64`) |
| GPU | NVIDIA GeForce RTX 3090 (24 GiB) |
| NVIDIA driver | `620.73.04` |
| Kernel | `6.18.65-1-lts` |
| Rust toolchain | `1.100.0` (edition 2024) |
| `wgpu` | `30.0.2` (`std`, `vulkan`, `wgsl` only) |
| `liquid-rust` | `=0.2.6` |
| `iced_core` / `iced_wgpu` | `ouro/layer-shell` rev `3dcc9055e26a835042fb4cf4c86b46d219a5a584` |

## Acceptance 8 — GPU P0-Window Budgets (`TIMESTAMP_QUERY_INSIDE_ENCODERS`)

Measured via `cargo test --offline --locked --features standalone --test slice5_gpu_budgets_and_soak rtx3090_p0_gpu_budgets -- --ignored --nocapture --test-threads=1` (60 warm-up frames skipped, 100 measured frames, 16-entry `GpuTimingRing` in `GpuTimingMode::Always`).

| Scene | Physical px | Scale | GPU p50 | GPU p95 | GPU p99 | RTX 3090 Budget (p95) | CPU prepare p95 | CPU encode p95 | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Bar | `3840x76` | 2 | 0.005 ms | 0.006 ms | 0.006 ms | `<= 0.50 ms` | 5.7 µs (`<= 300 µs`) | 42.1 µs (`<= 200 µs`) | PASS |
| Control centre (B1 default, tiles + base tint) | `840x1280` | 2 | 0.010 ms | 0.010 ms | 0.010 ms | `<= 0.60 ms` | 5.1 µs (`<= 300 µs`) | 34.6 µs (`<= 200 µs`) | PASS |
| Control centre (optional full-panel glass) | `840x1280` | 2 | 0.009 ms | 0.010 ms | 0.010 ms | `<= 1.00 ms` | 9.3 µs (`<= 300 µs`) | 78.6 µs (`<= 200 µs`) | PASS |
| Control centre stress | `1680x2480` | 2 | 0.028 ms | 0.029 ms | 0.029 ms | recorded | 7.2 µs | 74.0 µs | RECORDED |

*Note:* Laptop floor (NVIDIA T600 P0 + `>= 900`-frame P5/P8 whole-run ceiling) and Intel Iris Xe advisory runs are executed separately on the laptop under private headless sway.

## Acceptance 7 — Switching Soak (`render.look` toggles)

Measured via `rtx3090_switching_soak_100_toggles`:

| Metric | Measured (RTX 3090) | Bound | Result |
|---|---:|---:|---|
| 10 immediate-eviction toggles (`release_unused_after_s = 0`) VRAM drift | `<= 64 KiB` (glass & solid steady states) | `<= 64 KiB` | PASS |
| 100 kept-state toggles (`release_unused_after_s = 30`) RSS growth (last 75%) | `0 KiB` | `<= 1024 KiB` | PASS |
| Kept-state switch prepare p95 | `0.005 ms` (5 µs) | `<= 0.500 ms` | PASS |
| Evicted full-recreate prepare p95 (debug build, shader compile) | `99.154 ms` | recorded (debug; release shader cache warm) | RECORDED |
| Panics / uncaptured GPU errors | `0` | `0` | PASS |

## Acceptance 11 — Heap Allocation Verification (`--features alloc-tests`)

Measured via `cargo test --offline --locked --features alloc-tests,standalone --test slice5_alloc -- --nocapture` (and `--ignored` for GPU checks):

| Path | Allocations (`count_total`) | Bytes (`bytes_total`) | Bound | Result |
|---|---:|---:|---:|---|
| `solid::draw` (10 steady-state frames, 16 shapes + `BaseTint`) | `0` | `0` | `0` | PASS |
| `GlassScene` hot path (`begin_frame` / upsert / `end_frame` / `update` / `hit_test` / `shapes`, 10 frames) | `0` | `0` | `0` | PASS |
| `FrameCheck::finish` vs bare `CommandEncoder::finish` | `1` vs `1` (**delta `0`**) | `1008` vs `1008` (**delta `0`**) | delta `0` | PASS |
| `liquid-rust =0.2.6` `Renderer::render` baseline (`840x1280`, 8 shapes) | `6` | `1504` | recorded non-regression baseline | RECORDED |

## Acceptance 12 — GPU Memory Budget & Clean Release

Measured via `Device::generate_allocator_report()` in `rtx3090_vram_budget_and_release`:

| Scene | Delta above `solid` | Budget | Residual after `release_unused_after_s = 0` `trim()` | Residual Bound | Result |
|---|---:|---:|---:|---:|---|
| Control centre `840x1280` | `11.28 MiB` | `<= 24 MiB` | `0.1 KiB` | `<= 64 KiB` | PASS |
| Control centre stress `1680x2480` | `44.02 MiB` | `<= 64 MiB` | `0.1 KiB` | `<= 64 KiB` | PASS |

## Acceptance 16 — 1..64 Shape Stress (`840x1280`, Scales 1 & 2)

Measured via `rtx3090_stress_1_to_64_shapes` (RTX 3090):

| Scale | Shapes | GPU p50 | GPU p95 | GPU p99 | CPU (prepare+encode) p95 | Allocator VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.010 ms | 0.010 ms | 0.010 ms | 41.6 µs | 15.93 MiB |
| 1 | 4 | 0.010 ms | 0.010 ms | 0.010 ms | 105.1 µs | 15.93 MiB |
| 1 | 16 | 0.009 ms | 0.010 ms | 0.011 ms | 60.7 µs | 15.93 MiB |
| 1 | 32 | 0.010 ms | 0.010 ms | 0.011 ms | 65.9 µs | 15.93 MiB |
| 1 | 64 | 0.010 ms | 0.010 ms | 0.010 ms | 46.6 µs | 15.93 MiB |
| 2 | 1 | 0.009 ms | 0.010 ms | 0.010 ms | 56.9 µs | 15.93 MiB |
| 2 | 4 | 0.009 ms | 0.010 ms | 0.010 ms | 57.2 µs | 15.93 MiB |
| 2 | 16 | 0.010 ms | 0.010 ms | 0.010 ms | 60.6 µs | 15.93 MiB |
| 2 | 32 | 0.010 ms | 0.010 ms | 0.010 ms | 37.4 µs | 15.93 MiB |
| 2 | 64 | 0.010 ms | 0.010 ms | 0.010 ms | 68.0 µs | 15.93 MiB |

## Acceptance 15 — Upstream Compatibility Script

Run `scripts/check-render-upstream.sh --offline` (or without `--offline` to probe latest `liquid-rust` on crates.io in a disposable scratch directory; never modifies `Cargo.toml` or `Cargo.lock`).
