# irregular-position-continuous-batching
kind: iteration   agent: codex   ts: 2026-07-27T08:55:00Z
git_sha: 93e85e6
files: [crates/smid-runtime/src/engine.rs, crates/smid-component-tests/src/l1.rs, crates/smid-cli/src/main.rs, campaigns/l1-real.yaml]

## Change

Keep decode requests with unrelated absolute positions in one model batch.
Introduce an explicit row-position execution specification and apply exact
per-row RoPE rotations on CPU and CUDA. Arithmetic position batches retain the
existing one-launch RoPE path; irregular batches use one small RoPE launch per
row while every expensive model operator remains batched.

Add a strict paid-suite `BatchedRoPE` case with positions `[3, 11, 7]` and a
runtime reference test that compares explicit-row execution with independent
RoPE calls.

## Why

Continuous batching combines requests with different prompt lengths and
generation ages. The old scheduler detected non-arithmetic positions and
replayed the entire model once per request, forfeiting shared weight reads,
batched attention, and batched reduction. This change confines the unavoidable
per-request distinction to RoPE, a tiny activation-only operator, eliminating
the dominant throughput cliff without approximating positions.

## Verify

- `cargo test --workspace --no-fail-fast --quiet`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Runtime irregular-position reference and batched-decode regressions pass.
- L1 RoPE and full-suite CPU references pass; the paid suite grows to 21 cases.
- No paid GPU instance was provisioned.

## Next

Build, upload, and preflight a refreshed artifact with the RoPE tag added to
the strict slice. After fresh operator approval, validate irregular-position
row slicing on CUDA, then replace the per-row RoPE launches with one
position-buffer kernel if hardware traces show launch overhead is material.
