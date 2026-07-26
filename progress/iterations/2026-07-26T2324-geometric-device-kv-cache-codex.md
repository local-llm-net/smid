# geometric-device-kv-cache
kind: iteration   agent: codex   ts: 2026-07-26T23:24:00Z
git_sha: 4c81b71
files: [crates/smid-runtime/src/engine.rs]

## Change

Allocate device K/V buffers lazily at the current sequence requirement with a
16-row floor, then double per-layer capacity as needed up to the compiled
model context. Preserve every live K/V row using device-to-device copies.
Apply the same policy to single-request prefill/decode and batched decode.

## Why

The first attention call previously allocated the full context for every
layer of every admitted request. For 32K models that multiplied a short
prompt into gigabytes of immediate device allocation and made moderate batch
sizes prone to OOM independently of actual live tokens.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 465 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- CPU-testable policy regression covers initial allocation, power-of-two
  growth, exact context ceiling, small contexts, and over-limit rejection.
- CUDA execution of the growth copy remains a targeted L1/L2 validation item;
  no paid run was launched in this iteration.

## Next

Add device KV allocation/growth telemetry and a targeted CUDA component case,
then validate the new path on L1/L2 before the next release-gate campaign.
