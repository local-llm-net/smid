# device-kv-growth-verifier
kind: iteration   agent: codex   ts: 2026-07-26T23:25:00Z
git_sha: 8af9c12
files: [crates/smid-runtime/src/engine.rs, crates/smid-component-tests/src/l1.rs, crates/smid-cli/src/main.rs, crates/smid-orchestrate/src/layer.rs]

## Change

Add a 20-step GQA component case that crosses the device K/V cache's lazy
16-row allocation boundary. Feed deterministic, distinct K/V rows at every
step and compare the final post-growth output against the independent Rust
reference. Give attention its own canonical `kernel:attention` failure tag
instead of misclassifying it as normalization.

## Why

The geometric device-cache implementation had policy coverage but no component
case that executed its CUDA allocation-and-copy transition. Repeating identical
rows also made a lost-history bug less diagnostic. This case makes both the
growth and preservation requirements observable in the next L1 GPU run.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 466 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Targeted `smid-component-tests` L1 suite passes locally, including the
  20-step MHA/GQA cache-history reference comparison.
- No paid GPU resource was provisioned.

## Next

Wire component tags through the L1 command so `--only-tag kernel:attention`
actually narrows the on-box verifier, then prepare a fresh binary and exact
low-cost L1 CUDA validation plan for operator approval.
