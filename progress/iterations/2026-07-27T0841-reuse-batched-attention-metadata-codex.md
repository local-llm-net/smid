# reuse-batched-attention-metadata
kind: iteration   agent: codex   ts: 2026-07-27T08:41:00Z
git_sha: 7010e95
files: [crates/smid-runtime/src/engine.rs, crates/smid-component-tests/src/l1.rs]

## Change

Retain one packed CUDA metadata buffer per Attention node in the first
request's device cache and update it in place on later decode steps. Reallocate
only when the request batch size changes. Tighten strict L1 verification so its
three-step batched GQA case requires three K/V writes, three attention
launches, and exactly one physical metadata allocation.

## Why

Packing four metadata arrays into one transfer removed most launch setup, but
`htod_copy` still allocated a new device slice in every layer for every token.
For a stable 28-layer decode batch, the old path made 28 tiny CUDA allocations
per generated token. The new path allocates once per layer on the first step
and performs zero steady-state metadata allocations while preserving one
ordered upload per layer.

Cache ownership avoids a process-global scratch buffer and keeps concurrent
request groups isolated. Each public module call returns a host vector, so its
final device-to-host boundary completes the preceding asynchronous use before
the same buffer is updated on the next call.

## Verify

- `cargo test --workspace --no-fail-fast --quiet`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Focused multi-step batched-attention CPU reference suite passes.
- Strict CUDA assertions now enforce the one-allocation reuse contract.
- No paid GPU instance was provisioned.

## Next

Refresh the content-addressed L1 artifact and read-only preflight. After fresh
operator approval, run the strict five-tag slice to validate async buffer reuse
on CUDA, then use measured decode traces to choose the next launch or memory
bottleneck.
