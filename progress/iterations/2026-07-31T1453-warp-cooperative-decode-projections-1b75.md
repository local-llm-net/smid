# warp-cooperative-decode-projections
kind: iteration   agent: root   ts: 2026-07-31T14:53:47Z
files: [crates/smid-codegen-cuda/src/kernels.rs:1559,crates/smid-codegen-cuda/src/fused_kernels.rs:1569,docs/development/progress-analysis.md:198,docs/development/gpu-learning-batches.md:51]

## Change

Replaced the decode megakernel's scalar, output-thread Q/K/V projections with a warp-cooperative mapping. Each warp now reduces two output rows across contiguous K lanes, cooperatively reuses the shared activation tile, preserves the existing launch ABI, and still projects each K/V row exactly once in its owning GQA block. Partial final warps use their active width and mask; biased Qwen-style projections use global Q/K/V column indices.

## Verify

- Compared two and four output rows per warp by compiling production Qwen 3 Q/K-norm, Gemma 3 linear-RoPE, and Llama 3 static-pair-RoPE sources with CUDA 12.6 for sm89 and sm90.
- Four-row candidate registers for Qwen/Gemma/Llama: sm89 40/47/45, sm90 48/42/43. Every case had zero spills.
- Selected two rows because it retained coalesced BF16 weight reads while restoring the pre-rewrite register profile: sm89 40/40/40, sm90 32/32/40. Every case had zero spills. Shared memory remained 21,072/45,264/23,056 bytes respectively.
- All 87 `smid-codegen-cuda` tests passed, including source contracts for partial warps and learned projection biases.
- The attention numerical component test passed.
- `cargo test --workspace --all-targets` passed.
- Strict `cargo clippy --workspace --all-targets --all-features -- -D warnings`, formatting, and whitespace checks passed.
- Paid GPU spend: $0.00. Live H100/L4 timing remains in the next consolidated artifact campaign rather than provisioning for this micro-change.

## Next

Commit and push the coalesced projection mapping. Continue the local megakernel audit and accumulate the next high-confidence source batch before repackaging the pinned two-SKU artifact; retain four rows as a measured live-tuning arm if kernel timings show projection-round overhead dominates occupancy.
