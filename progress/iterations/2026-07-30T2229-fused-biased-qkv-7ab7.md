# fused-biased-qkv
kind: iteration   agent: dipankar   ts: 2026-07-30T22:29:42Z
git_sha: f7ddafd
files: [crates/smid-codegen-cuda/src/fusion.rs,crates/smid-codegen-cuda/src/fused_kernels.rs,crates/smid-runtime/src/engine.rs,crates/smid-component-tests/src/l1.rs]

## Change

- Coalesced three adjacent Qwen-style `MatMul -> BiasAdd` projection groups that share one activation into one six-node, three-output fusion group.
- Extended the exact BF16 CUDA multi-output ABI and runtime launch path with three learned bias resources.
- Added biased-QKV numerical, planner, telemetry, real-Qwen topology, paid-matrix, and CUDA compilation coverage.

## Why

- Qwen attention projections use learned biases, so the prior unbiased QKV fusion did not cover a major production model family.
- This removes two kernel launches per layer versus three independently fused `MatMul -> BiasAdd` kernels: 56 launches per token for a 28-layer Qwen2.5-7B topology.
- The optimization preserves three required QKV output tensors and does not claim to eliminate their memory traffic.

## Verify

- Real two-layer biased-Qwen topology produces one six-node QKV fusion group per layer.
- Exact BF16 M=1 and M=16 biased-QKV cases match the CPU reference; the paid L1 matrix grows from 34 to 36 cases and the local full matrix passes 33/33.
- CUDA 12.6 compiles the generated 15-argument biased-QKV kernels.
- `cargo test --workspace` passes, including codegen 80/80, runtime 108/108, CLI 46/46, and component 20 passed/1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`, and `git diff --check` pass.

## Next

- Commit and push the biased-QKV batch, then attack the next full-block boundary without rebuilding a portable artifact after every code change.
