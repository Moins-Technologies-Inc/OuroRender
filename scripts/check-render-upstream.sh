#!/usr/bin/env bash
# CORE-001 acceptance 15: upstream compatibility check for `ouro-render`.
#
# NEVER auto-bumps `Cargo.toml` or `Cargo.lock` in the working tree.
# Copies the crate into a disposable scratch directory, verifies Criterion 1 build-graph
# invariants, checks latest upstream `liquid-rust` (when online), and runs coverage/conformance.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

OFFLINE=0
RUN_GPU=0
for arg in "$@"; do
  case "$arg" in
    --offline) OFFLINE=1 ;;
    --gpu) RUN_GPU=1 ;;
    -h|--help)
      cat <<'USAGE'
Usage: scripts/check-render-upstream.sh [--offline] [--gpu]

Runs non-destructive upstream compatibility and Criterion 1 build-graph checks
for ouro-render inside a disposable scratch directory. Never modifies the repo.

Options:
  --offline   Skip crates.io / git network queries; verify current pins offline.
  --gpu       Also run #[ignore] GPU conformance and budget tests on Vulkan.
USAGE
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/ouro-render-upstream.XXXXXX")"
cleanup() {
  rm -rf -- "$SCRATCH"
}
trap cleanup EXIT

echo "==> Copying ouro-render to scratch workspace (excluding .git and target)"
cp -a "$REPO_ROOT/Cargo.toml" "$REPO_ROOT/Cargo.lock" "$REPO_ROOT/rust-toolchain.toml" \
      "$REPO_ROOT/clippy.toml" "$REPO_ROOT/deny.toml" "$REPO_ROOT/src" "$REPO_ROOT/tests" \
      "$SCRATCH/"
if [ -d "$REPO_ROOT/.cargo" ]; then
  cp -a "$REPO_ROOT/.cargo" "$SCRATCH/"
fi

cd "$SCRATCH"
export RUSTUP_AUTO_INSTALL=0

CARGO_FLAGS=()
if [ "$OFFLINE" -eq 1 ]; then
  CARGO_FLAGS+=(--offline --locked)
fi

echo "==> 1. Criterion 1: single wgpu 30.x, zero duplicate wgpu/naga, Vulkan-only features"
WGPU_VERSIONS="$(cargo tree "${CARGO_FLAGS[@]}" -i wgpu --depth 0 | grep -E '^wgpu v' | sort -u)"
echo "$WGPU_VERSIONS"
WGPU_COUNT="$(printf '%s\n' "$WGPU_VERSIONS" | grep -c '^wgpu v30\.' || true)"
if [ "$WGPU_COUNT" -ne 1 ]; then
  echo "FAIL: expected exactly one wgpu 30.x version, got:" >&2
  echo "$WGPU_VERSIONS" >&2
  exit 1
fi

DUP_WGPU="$(cargo tree "${CARGO_FLAGS[@]}" -d | grep -E '^(wgpu|naga) ' || true)"
if [ -n "$DUP_WGPU" ]; then
  echo "FAIL: duplicate wgpu/naga versions detected:" >&2
  echo "$DUP_WGPU" >&2
  exit 1
fi

FORBIDDEN="$(cargo tree "${CARGO_FLAGS[@]}" | grep -E '\b(glow|khronos-egl|metal|d3d12|tiny-skia|pollster) v' || true)"
if [ -n "$FORBIDDEN" ]; then
  echo "FAIL: forbidden backend or second-runtime crate detected:" >&2
  echo "$FORBIDDEN" >&2
  exit 1
fi

echo "==> 2. Criterion 1: --no-default-features CLI/data-only graph check"
cargo check "${CARGO_FLAGS[@]}" --no-default-features
CLI_LEAKS="$(cargo tree "${CARGO_FLAGS[@]}" --no-default-features -e normal | grep -E '\b(iced|wgpu|naga|liquid-rust|ouro-capture|wayland-|smithay-)' || true)"
if [ -n "$CLI_LEAKS" ]; then
  echo "FAIL: GPU/Wayland crate leaked into --no-default-features:" >&2
  echo "$CLI_LEAKS" >&2
  exit 1
fi

echo "==> 3. Coverage test (tests/coverage.rs) against pinned liquid-rust =0.2.6"
cargo test "${CARGO_FLAGS[@]}" --test coverage

if [ "$OFFLINE" -eq 0 ]; then
  echo "==> 4. Probing latest liquid-rust release in scratch copy (repo untouched)"
  if sed -i 's/liquid-rust = { version = "=0\.2\.6"/liquid-rust = { version = "0.2"/' Cargo.toml; then
    if cargo update -p liquid-rust && cargo test --test coverage; then
      NEW_VER="$(cargo tree -i liquid-rust --depth 0 | grep -E '^liquid-rust v' | head -n 1)"
      echo "UPSTREAM_LIQUID_RUST_COMPAT: PASS ($NEW_VER)"
    else
      echo "UPSTREAM_LIQUID_RUST_COMPAT: FAIL (pin =0.2.6 must stay)" >&2
    fi
  fi
else
  echo "==> 4. Offline mode: skipped crates.io liquid-rust probe (pin =0.2.6 verified)"
fi

if [ "$RUN_GPU" -eq 1 ]; then
  echo "==> 5. Running opt-in GPU conformance & budget tests"
  cargo test "${CARGO_FLAGS[@]}" --features standalone --test slice3_gpu_standalone -- --ignored
  cargo test "${CARGO_FLAGS[@]}" --features standalone --test slice5_gpu_budgets_and_soak -- --ignored
fi

echo "==> Upstream compatibility check complete (repository working tree untouched)."
