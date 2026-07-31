# cache-tiled-megakernel-softmax
kind: iteration   agent: root   ts: 2026-07-31T22:33:15Z
files: [crates/smid-codegen-cuda/src/kernels.rs,crates/smid-codegen-cuda/src/fused_kernels.rs,crates/smid-component-tests/src/l1.rs,crates/smid-component-tests/src/reference.rs,crates/smid-cli/src/main.rs,docs/development/gpu-learning-batches.md,docs/development/progress-analysis.md]

## Change

- Reworked the fused decode megakernel to process attention scores and online-softmax coefficients as one 16-token cache tile. Warp-aligned heads cooperatively stage every score reduction, one warp per query head advances the exact token-ordered max/denominator recurrence, and all value lanes then consume the staged coefficients.
- Reduced the full-tile synchronization contract from 65 block barriers (one cache load plus four per token) to four barriers: cache load, score completion, coefficient visibility, and safe tile reuse.
- Preserved a scalar score-tile fallback for unusual non-warp-aligned head geometry and retained the exact recurrence order rather than changing the numerical algorithm.
- Added a production-width Gemma 2-style L1 case with cap 50 and intentionally stress-scaled Q/K projections, proving the changed tanh-softcap path is numerically observable. The paid L1 matrix grows from 42 to 43 cases.

## Why

The prior megakernel removed intermediate launches but still synchronized the entire block four times for every cached token. At the 16-token cache-tile size that made barrier latency a dominant serialized cost. Batching the reductions and coefficients amortizes that coordination while keeping the online-softmax recurrence and value accumulation exact.

## Verify

- `cargo test --workspace --all-targets` passed, including 88 CUDA-codegen tests, the expanded 11-case attention matrix, the 40-case local full-L1 matrix, the 43-case paid-suite contract, and the exact tiled-versus-scalar recurrence proof.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` passed.
- `cargo fmt --all` and `git diff --check` passed.
- CUDA 12.6 compiled generated Qwen 3, Gemma 3, Llama 3, and Gemma 2 softcap sources for both sm89 and sm90 with zero spill loads/stores.
- The Gemma 2 fused kernel uses 40 registers on sm89 and 32 on sm90, 42,256 bytes shared memory, and a 32-byte stack frame. Qwen 3 uses 42/32 registers and 21,840 bytes shared; Gemma 3 uses 48/32 and 47,840 bytes; Llama 3 uses 40/32 and 24,608 bytes.
- The Gemma 2 capped/uncapped control test requires a maximum output delta above `1e-3`, preventing a nominal softcap case whose inputs never activate the nonlinearity.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Continue accumulating high-confidence megakernel changes before rebuilding the portable artifact. Audit the remaining projection and value-accumulation bottlenecks, add discriminating cases for any affected model policies, and then run the paired H100/L4 confidence batch against one pushed source/artifact snapshot.
