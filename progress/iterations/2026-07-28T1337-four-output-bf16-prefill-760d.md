# four-output-bf16-prefill
kind: iteration   agent: codex   ts: 2026-07-28T13:37:42Z
files: [crates/smid-codegen-cuda/src/kernels.rs:96,crates/smid-runtime/src/engine.rs:491,docs/development/progress-analysis.md:157]

## Change
Expanded the exact-quality BF16-weight prefill fallback from one 16x16 output tile to one 32x32 output tile per 16x16-thread block. Each thread computes four outputs, each staged activation/weight is reused across 32 outputs, and BF16 shared rows carry one padding element to eliminate the former column-read bank conflict. Every accumulator still visits K in increasing order with explicit F32 fmaf operations.

## Verify
- Focused codegen tests: 2/2 passed; runtime launch test: 1/1 passed with partial 9x10, 17x17, and 33x33 edges.
- Exact emitted BF16 module compiled successfully for sm_80 with NVCC under CUDA 12.6.
- Full workspace tests passed with no failures; smid-runtime passed 104/104.
- cargo clippy --workspace --all-targets -- -D warnings, cargo fmt --check, and git diff --check passed.
- For aligned Qwen dimensions at M=512, blocks per projection fall from 7,168 to 1,792, exactly 4x fewer; global operand reuse rises from 16x to 32x.
- Reclaimed 9.5 GiB and 14,126 development-cache files after validation.

## Next
Commit and push the implementation checkpoint, then refresh the portable campaign artifact once from the pushed revision. Live numerical and throughput validation still belongs to a separately approved GPU run.
