# fused-standard-rope-attention
kind: iteration   agent: codex   ts: 2026-07-30T23:18:47Z
files: [crates/smid-codegen-cuda/src/kernels.rs,crates/smid-runtime/src/engine.rs,crates/smid-component-tests/src/l1.rs,docs/development/gpu-learning-batches.md]

## Change

- Folded standard split-half Q/K rotary position embedding into the attention kernel for single-request decode and prefill.
- Rotated Q is consumed directly by the attention tile; current K is rotated while scoring and the rotated value is persisted with V in the same launch.
- Added fusion planning, CUDA emission, runtime dispatch, launch telemetry, strict health acceptance, a multi-step GQA component case, and real Llama/Qwen topology assertions.
- Added a confidence-batched GPU plan covering H100 and L4 correctness, real-model fingerprints, paired fusion A/B measurements, and one artifact build per batch.

## Why

- Standard RoPE previously required two standalone launches per layer before attention. This removes another 56 launches per token on a 28-layer Qwen2.5 model, after the prior attention-owned K/V append improvement.
- The kernel needs no grid-wide synchronization: each Q-head block rotates its Q tile, current K is available directly from the raw input, and one Q-head block per KV head owns cache persistence.
- Scaled RoPE, explicit irregular positions, and multi-request batches retain the known-correct per-node fallback.

## Verify

- The complete workspace suite passes, including runtime 108/108, CUDA codegen 81/81, component tests 20/20 plus one ignored diagnostic, CLI 46/46, and real Llama/Qwen e2e topology.
- Local kernel coverage passes 34/34 and the paid L1 matrix now contains 37 cases.
- CUDA 12.6 compiled the generated real-Llama CUDA module for sm_90.
- `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`, and `git diff --check` pass.

## Next

- Accumulate the next high-confidence kernel improvements locally, then cut one pushed content-addressed artifact and run the planned H100/L4 batch: strict 37-case L1, real-family L2 including scaled-RoPE fallback, and paired fusion-off/on performance measurements.
- Use the paired result to decide whether repeated current-K rotation under GQA is outweighed by the two-launch reduction; do not promote on launch count alone.
