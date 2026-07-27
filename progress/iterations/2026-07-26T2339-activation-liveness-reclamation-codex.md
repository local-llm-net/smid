# activation-liveness-reclamation
kind: iteration   agent: codex   ts: 2026-07-26T23:39:00Z
git_sha: fdc4c5f
files: [crates/smid-runtime/src/engine.rs]

## Change

Precompute compact tensor-consumer metadata for every Engine and clone only its
count vector per forward pass. Remove activations from the runtime tensor table
immediately after their last input edge executes, including every edge inside a
successfully dispatched fusion group. Preserve fan-out/residual activations
until their final consumer.

Stop retaining each intermediate a second time through `final_out`; only the
actual last node/group output is held for the public return value.

## Why

The runtime previously retained every host or CUDA activation until the entire
forward pass completed. Decode tensors are small, but prefill multiplies every
layer intermediate by prompt length, unnecessarily inflating peak VRAM and
delaying CUDA memory-pool reuse across Llama, Mistral, Qwen, Phi, and Gemma
dense graphs.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 478 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Residual/fan-out regression proves the producer survives its first consumer,
  is reclaimed after its second, and produces the exact expected module output.
- All eight Engine construction paths initialize immutable liveness metadata.

## Next

Build, upload, pin, and read-only preflight the refreshed strict-device L1
artifact. Then continue auditing per-layer batched-attention metadata transfers
while paid CUDA execution remains approval-gated.
