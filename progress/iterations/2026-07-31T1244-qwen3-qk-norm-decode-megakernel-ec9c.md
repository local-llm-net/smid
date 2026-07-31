# qwen3-qk-norm-decode-megakernel
kind: iteration   agent: root   ts: 2026-07-31T12:44:32Z
files: [crates/smid-codegen-cuda/src/fusion.rs,crates/smid-codegen-cuda/src/kernels.rs,crates/smid-runtime/src/engine.rs,crates/smid-component-tests/src/l1.rs]

## Change

- Recognize unbiased and learned-bias decode graphs that insert per-head Q/K RMSNorm between Q/K projection and standard RoPE.
- Fold both RMS reductions and learned gamma applications into the head-owned QKV→RoPE→KV-append→GQA megakernel; retain QKV, standalone Norm, and fused RoPE-attention fallbacks.
- Thread optional Q/K gamma buffers through generated CUDA and the runtime launch ABI.
- Add a production-geometry Qwen 3 L1 case (16 Q heads, 8 KV heads, head dimension 128, hidden size 1024, theta 1,000,000, epsilon 1e-6) with independent reference normalization.
- Expand the paid matrix to 40 cases and retarget the alternating confidence A/B to the split-versus-one-launch Qwen 3 boundary.

## Why

Qwen 3 could not enter the full decode megakernel because its mandatory per-head Q/K normalization split projection from RoPE. These reductions naturally belong to the existing head-owned block and avoid materializing two projection-sized intermediates plus three additional kernel boundaries.

## Verify

- `cargo test --workspace --all-targets`: green.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`: green at MSRV 1.79.
- `cargo fmt --all -- --check` and `git diff --check`: green.
- Local attention matrix: 8/8, including four Qwen 3 cache-building steps against an independent epsilon-aware reference.
- CUDA 12.6 production geometry: sm_89 uses 40 registers and 21,072 B shared memory; sm_90 uses 32 registers and 21,072 B shared memory; both have zero spill loads/stores.
- The final source changes only the embedded Qwen RoPE theta from the earlier structurally identical production-geometry compile; a final Docker recompile was attempted but the shared daemon stalled before starting a container. Never-started containers were removed.
- Paid GPU spend: $0.00; no Vast instance or volume provisioned.

## Next

Package and pin this pushed source in the next confidence artifact, then run the existing H100/L4 batch to decide Qwen 3 megakernel enablement by numerical identity, launch contract, paired speedup, and stability. Continue the family audit with Gemma 3 linear-RoPE support at the same boundary.
