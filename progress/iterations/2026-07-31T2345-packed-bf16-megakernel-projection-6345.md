# packed-bf16-megakernel-projection
kind: iteration   agent: root   ts: 2026-07-31T23:45:56Z
files: [crates/smid-codegen-cuda/src/kernels.rs:1780,crates/smid-codegen-cuda/src/fused_kernels.rs:1574,docs/development/progress-analysis.md:204]

## Change

The full decode megakernel now uses aligned `__nv_bfloat162` weight loads for pair-aligned decoder widths. Each projection lane consumes two adjacent K values per loop trip, halves dynamic weight-load and loop-control instructions, and retains F32 activation values, F32 fused multiply-add accumulation, the architecture-tiered two/four output microtiles, and the existing scalar fallback for odd hidden widths.

## Verify

- Source contracts require packed `.x`/`.y` conversion on even widths and the original scalar loop on an odd-width fixture.
- `cargo test -p smid-codegen-cuda`: 88/88 passed.
- `cargo test --workspace --all-targets`: all non-ignored tests passed.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`: passed.
- `cargo fmt --all -- --check` and `git diff --check`: passed.
- CUDA 12.6 compiled all six generated decode cases for `sm_89` and `sm_90` with zero spills. Hopper remained at 32 registers for every production-family case. Ada stayed unchanged for Qwen 2 (48), Gemma 2 (40), and Llama 3 (40), moved Qwen 3 from 47 to 48 and Gemma 3 from 54 to 56, while the generic case improved from 48 to 40.
- Qwen 2 `sm_89` SASS changed the projection loop's four scalar `LDG.E.U16` weight instructions to four packed `LDG.E` instructions over half as many dynamic loop trips, with the same number of source FMAs and no spill regression.
- Paid GPU spend: $0.00; no instance or volume was provisioned. The next pinned confidence batch must still enforce the numerical A/B tolerance because pair assignment changes floating-point reduction order.

## Next

Commit and push the packed projection change. This completes a three-change source batch (shared RoPE table, in-place Q/K rotation, packed BF16 projection loads); build and publish one exact-source portable artifact, repin the H100/L4 confidence campaign, and run its no-provision preflight before any paid launch.
