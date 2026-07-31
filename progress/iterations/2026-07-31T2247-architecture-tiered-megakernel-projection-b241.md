# architecture-tiered-megakernel-projection
kind: iteration   agent: root   ts: 2026-07-31T22:47:47Z
files: [crates/smid-codegen-cuda/src/kernels.rs,crates/smid-codegen-cuda/src/fused_kernels.rs,docs/development/gpu-learning-batches.md,docs/development/progress-analysis.md]

## Change

- Expanded the fused decode projection microtile from two to four output rows per warp on pre-Hopper CUDA architectures. This halves the number of projection rounds, activation-tile loads, and paired block barriers for the same exact BF16 Q/K/V dot products.
- Kept two rows per warp on Hopper via compile-time `__CUDA_ARCH__` specialization. The generated source removes the extra accumulator declarations and operations entirely on sm90 rather than paying their register cost behind a runtime branch.
- Added source contracts for both architecture tiers and all four accumulator slots.

## Why

A fixed four-row experiment stayed spill-free but raised the Qwen 3 sm90 megakernel from 32 to 48 registers, potentially reducing Hopper residency. On sm89 the added registers did not change the limiting resource for any tested family: Qwen remains shared-memory limited, Gemma 2/3 remain shared-memory or block-size limited, Llama 3 remains thread limited, and the small geometry remains shared-memory limited. Architecture-tiering captures the Ada round reduction without sacrificing Hopper's lower register tier.

## Verify

- CUDA 12.6 compiled five generated sources (standard stress, Qwen 3 Q/K Norm, Gemma 2 softcap, Gemma 3 linear RoPE, and Llama 3 pair RoPE) for sm89 and sm90 with zero spill loads/stores.
- Tiered fused-kernel resources (sm89/sm90 registers): standard 48/32, Qwen 3 47/32, Gemma 2 40/32, Gemma 3 54/32, and Llama 3 40/32. Shared-memory footprints are unchanged from the two-row kernel.
- The fixed-four exploratory build measured Qwen 3 at 47/48 registers; the final sm90 preprocessor tier restores 32 registers, directly verifying that guarded slots are compiled out.
- `cargo test --workspace --all-targets` passed, including all 88 CUDA-codegen tests and the complete component matrices.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo fmt --all -- --check`, and `git diff --check` passed.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Add a full biased Qwen 2/2.5 decode L1 discriminator so the already-supported biased projection-to-attention megakernel is validated end to end, then rebuild one portable artifact containing the accumulated tiled-softmax and architecture-tiered projection changes for the paired H100/L4 confidence batch.
