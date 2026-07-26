# runtime-op-semantics
kind: iteration   agent: codex   ts: 2026-07-26T23:14:00Z
git_sha: be7a975
files: [crates/smid-runtime/src/engine.rs]

## Change

Execute generic two-input `Gather` against its supplied table with shape and
index validation. Implement scalar flat-input `Reduce(Sum)` and `Reduce(Max)`
instead of returning their input unchanged. Replace pass-through execution of
unimplemented Contract, explicit KV, and Sample nodes with descriptive errors.

## Why

Silent pass-through made CPU-reference and component-fingerprint paths agree
on outputs that did not implement the IR operation. Generic Gather also
ignored its table input and returned zeros, so a passing L2 comparison could
still be semantically false.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 455 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- New runtime regressions verify gather outputs and validation, sum/max
  results, and fail-closed behavior for unsupported IR execution.

## Next

Make L2 fingerprint capture propagate device-to-host observer failures instead
of hashing an empty fallback and potentially reporting a false comparison.
