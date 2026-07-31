# in-place-megakernel-rope-rotation
kind: iteration   agent: root   ts: 2026-07-31T23:29:50Z
files: [crates/smid-codegen-cuda/src/kernels.rs:1918,crates/smid-codegen-cuda/src/fused_kernels.rs:1587,docs/development/progress-analysis.md:211]

## Change

The full decode megakernel now rotates projected Q and K in place. One thread owns both halves of each RoPE pair, reads both original values before either write, and then stores both rotated values back into the projection buffers. The existing post-rotation block barrier makes the rewritten buffers visible to cache persistence and score reduction. This removes the duplicate `q_rotated` and `k_rotated` shared arrays without adding a synchronization phase.

## Verify

- `cargo test -p smid-codegen-cuda`: 88/88 passed, including source contracts that reject duplicate rotation arrays and require one producer to write both halves.
- `cargo test --workspace --all-targets`: all non-ignored tests passed.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`: passed.
- `cargo fmt --all -- --check` and `git diff --check`: passed.
- CUDA 12.6 compiled all six exact generated decode cases for `sm_89` and `sm_90` with zero spills and unchanged register tiers. Shared-memory reductions were: generic A/B 6,160 bytes; Qwen 2/2.5 bias 29,368 to 25,272; Gemma 2 softcap to 40,208; Qwen 3 QK norm 22,352 to 20,816; Gemma 3 linear RoPE 48,864 to 43,744; Llama 3 piecewise RoPE 25,120 to 22,560.
- Gemma 3's static shared-memory margin below 48 KiB increased from 288 bytes to 5,408 bytes.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Commit and push the in-place rotation change. Continue the decode audit at the cache/value phase, with special attention to eliminating redundant shared state or cache traffic while preserving the token-ordered online-softmax recurrence. Keep accumulating validated source changes for the next pinned H100/L4 confidence batch.
