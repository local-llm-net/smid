# packed-bf16-fused-decode
kind: iteration   agent: root   ts: 2026-08-01T11:18:49Z
files: [crates/smid-codegen-cuda/src/fused_kernels.rs:542,crates/smid-runtime/src/engine.rs:1674]

## Change

Propagated the independently gated packed BF16 decode load path through the real fusion boundaries: MatMul→SiLU/GELU/Bias/Add/Mul pointwise epilogues, shared-input Q/K/V projections with or without learned biases, and the nested QKV projection fallback used beside fused RoPE-attention. Pair-aligned widths emit `_gemv_packed` companions; `SMID_PACKED_BF16_GEMV=1` selects them for decode while scalar symbols remain the default and odd K widths do not emit packed companions.

Expanded the retained diagnostic module to cover standalone, fused-pointwise, and fused-QKV production symbols. Updated both runtime PTX registration paths and nested fallback preflight so every emitted companion is resolvable before dispatch.

## Verify

- CUDA 12.6 compiled the diagnostic source for sm89 and sm90 with zero spill loads/stores across standalone, fused-pointwise, and fused-QKV packed companions.
- Pointwise fused GEMV: sm89 scalar 29 registers / packed 31; sm90 scalar 31 / packed 31.
- Shared QKV GEMV: sm89 scalar 31 registers / packed 29; sm90 scalar 31 / packed 32.
- Nested Qwen 3 QKV fallback reproduced the same zero-spill 31→29 sm89 and 31→32 sm90 register change. Its full decode megakernel remained zero-spill at 48 registers on sm89 and 32 on sm90.
- Generated-source contracts cover packed symbols, `__nv_bfloat162` loads, pointwise transforms, shared projection pointer selection, nested fallback names, and odd-K omission.
- `cargo test --workspace`: pass across all crates and doc tests.
- `cargo clippy --workspace --all-targets -- -D warnings`: pass.
- `cargo check --workspace --all-targets`: pass.
- `cargo test -p smid-codegen-cuda`: 88 pass, one diagnostic test ignored.
- `cargo fmt --all -- --check` and `git diff --check`: pass.
- Paid GPU spend: $0.00; no Vast instance or volume was provisioned.

## Next

Commit and push this fusion-complete packed-load iteration. Accumulate at least one more locally validated performance boundary before rebuilding the campaign artifact. The next cross-SKU confidence artifact should run with `SMID_PACKED_BF16_GEMV=1` so the full L1/L2 matrices validate standalone and fused dispatch while the embedded paired experiment still compiles scalar and packed engines independently for attribution.
