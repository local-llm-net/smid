# single-launch-explicit-rope
kind: iteration   agent: codex   ts: 2026-07-27T09:24:00Z
git_sha: 74411ce
files: [crates/smid-codegen-cuda/src/kernels.rs, crates/smid-codegen-cuda/src/emitter.rs, crates/smid-runtime/src/engine.rs]

## Change

Emit and register a node-specific CUDA RoPE kernel that reads one explicit
absolute position per request row. Replace irregular continuous batching's
per-request RoPE launches with one launch per RoPE node. Production batches
retain one cache-owned position buffer, update it once per decode step, and
share it across all RoPE nodes.

Also register batched-attention helpers in the auto-detect CUDA path; the
weighted path already registered them, but strict f32 component compilation
did not.

## Why

Keeping the model body batched removed the dominant irregular-age throughput
cliff, but N RoPE launches per node still scaled launch overhead with request
count. The explicit-position kernel makes that cost constant while preserving
every row's exact position. Reusing the tiny position buffer removes its
steady-state device allocation as well.

## Verify

- `cargo test --workspace --no-fail-fast --quiet`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Codegen regression locks the position-pointer ABI and exact row lookup.
- Runtime and L1 irregular-position reference cases pass.
- No paid GPU instance was provisioned.

## Next

Refresh and preflight the strict six-tag artifact. With fresh approval, run it
on CUDA to validate helper symbol registration, one-launch irregular RoPE, and
cache-owned position/attention metadata reuse.
