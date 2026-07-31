# warp-cooperative-megakernel-scores
kind: iteration   agent: root   ts: 2026-07-31T15:27:20Z
files: [crates/smid-codegen-cuda/src/kernels.rs:1640,crates/smid-codegen-cuda/src/fused_kernels.rs:1530,docs/development/progress-analysis.md:198,docs/development/gpu-learning-batches.md:51]

## Change

Replaced the full decode megakernel's serialized attention score dot product with a two-stage warp-cooperative reduction for warp-aligned production heads. Every Q-head row now computes its Q/K products across all head-dimension lanes, reduces within each warp, and combines the warp sums before online softmax. Sub-warp and non-warp-aligned head geometries retain the prior scalar reducer, preserving the existing fusion surface rather than mixing lanes across heads. Score softcapping is applied to the cooperatively reduced value.

## Verify

- All 87 `smid-codegen-cuda` tests passed, including cooperative, unusual-geometry fallback, and softcap source contracts.
- The attention numerical component suite passed.
- Production Qwen 3 Q/K-norm, Gemma 3 linear-RoPE, and Llama 3 static-pair-RoPE sources compiled with CUDA 12.6 for sm89 and sm90; every candidate had zero spills.
- Qwen registers/shared memory: sm89 42 / 21,104 bytes; sm90 40 / 21,104 bytes.
- Gemma registers/shared memory: sm89 45 / 45,392 bytes; sm90 32 / 45,392 bytes.
- Llama registers/shared memory: sm89 40 / 23,120 bytes; sm90 40 / 23,120 bytes.
- The cooperative scratch is only 32/128/64 bytes for Qwen/Gemma/Llama respectively. Register increases versus the coalesced-projection baseline are explicitly retained for the paired live timing decision: Qwen +2/+8, Gemma +5/+0, Llama +0/+0 on sm89/sm90.
- Strict all-feature Clippy, formatting, whitespace checks, and the full workspace all-target matrix passed.
- Paid GPU spend: $0.00. The feature remains behind `SMID_FUSED_DECODE_MEGAKERNEL=1`; the next consolidated H100/L4 campaign will measure whether reduced score serialization outweighs the Qwen/Gemma occupancy change.

## Next

Commit and push the cooperative score reducer. Continue auditing major-family boundaries and batch another meaningful source change before repackaging the pinned campaign artifact; use the paired H100/L4 result, not static resource counts alone, for promotion.
