# l2-real-device-dispatch
kind: iteration   agent: codex   ts: 2026-07-26T23:16:00Z
git_sha: bac8dba
files: [crates/smid-runtime/src/engine.rs, crates/smid-component-tests/src/l2.rs, crates/smid-cli/src/main.rs]

## Change

Compile L2's real engine with the case weights so weighted MatMuls receive
device-resident weights. In strict paid mode, require CUDA, require device
activations, and verify every GPU-dispatchable node ID has a registered
kernel. Export `SMID_DEVICE_ACTIVATIONS=1` for orchestrated L2 runs.

## Why

L2 previously called weightless `Engine::compile`, assigned weights only
after compilation, and left device activations disabled. Weighted MatMuls and
most other operations could therefore execute through the same CPU path as
the reference while an aggregate kernel count still made the paid comparison
look valid.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 457 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Onstart regression requires strict kernels, device activations, and the L2
  fingerprint command together.

## Next

Audit L2 result reporting and failure artifacts so strict engine errors retain
enough reference and backend context for an offline fix without another run.
