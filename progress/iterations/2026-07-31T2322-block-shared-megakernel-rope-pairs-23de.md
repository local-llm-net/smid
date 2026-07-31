# block-shared-megakernel-rope-pairs
kind: iteration   agent: root   ts: 2026-07-31T23:22:51Z
files: [crates/smid-codegen-cuda/src/kernels.rs:1567,crates/smid-codegen-cuda/src/fused_kernels.rs:1622,docs/development/progress-analysis.md:203]

## Change

The full decode megakernel now computes each RoPE frequency and matching sine/cosine pair once per KV-owned block, stages the half-head table in shared memory, and reuses it across both halves of every Q/K row. This removes `2 * q_per_kv` redundant `powf`/`cosf`/`sinf` evaluations per pair while preserving the existing transcendental functions and exact per-pair arithmetic. Static Llama 3 factors are indexed by the table-producing dimension.

## Verify

- `cargo test -p smid-codegen-cuda`: 88/88 passed, including source contracts for one table producer and one sine/cosine evaluation site.
- `cargo test --workspace --all-targets`: all non-ignored tests passed.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`: passed.
- `cargo fmt --all -- --check` and `git diff --check`: passed.
- CUDA 12.6 compiled exact generated sources for `sm_89` and `sm_90` with zero spills: Qwen 2/2.5 bias (48/32 registers, 29,368-byte shared memory), Llama 3 piecewise RoPE (40/32 registers, 25,120-byte shared memory), Qwen 3 QK norm (47/32 registers, 22,352-byte shared memory), and Gemma 3 linear RoPE (54/32 registers, 48,864-byte shared memory). Gemma 3 remains 288 bytes below the 48 KiB static shared-memory limit.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Commit and push this arithmetic-deduplication change, then audit the value-accumulation and output-projection phases for the next independently measurable decode optimization. Batch the resulting source changes into the next pinned H100/L4 confidence artifact before any paid launch.
