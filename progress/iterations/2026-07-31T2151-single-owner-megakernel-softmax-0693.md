# single-owner-megakernel-softmax
kind: iteration   agent: root   ts: 2026-07-31T21:51:24Z
files: [crates/smid-codegen-cuda/src/kernels.rs:1860,crates/smid-codegen-cuda/src/fused_kernels.rs:1570,docs/development/progress-analysis.md:202,docs/development/gpu-learning-batches.md:52]

## Change

Moved the full decode megakernel's online-softmax scalar state to one owner lane per Q head. Running max, denominator, alpha, and probability are shared once per head; only lane zero evaluates the two exponentials for each cache row, and all head-dimension lanes consume the broadcast coefficients for their independent V accumulators. This removes identical per-lane SFU work while preserving the existing online-softmax update order and kernel ABI.

## Verify

- Fast-forward-only pull confirmed `main` was already synchronized with `origin/main` before editing.
- All 87 `smid-codegen-cuda` tests passed. Source contracts require exactly two `expf` sites, shared max/denominator state, coefficient broadcast, final shared denominator use, cooperative score reduction, and softcap preservation.
- The attention numerical component suite passed.
- Production Qwen 3 Q/K-norm, Gemma 3 linear-RoPE, and Llama 3 static-pair-RoPE sources compiled with CUDA 12.6 for sm89 and sm90; all six candidates had zero spills.
- Selected shared-state registers/shared memory: Qwen sm89 40 and sm90 40 / 21,136 bytes; Gemma sm89 45 and sm90 40 / 45,456 bytes; Llama sm89 40 and sm90 40 / 23,184 bytes.
- Relative to the prior cooperative-score kernel, Qwen sm89 improves 42→40 registers while sm90 stays 40; Llama remains 40/40; Gemma remains 45 on sm89 but changes 32→40 on sm90. Added shared state is 32/64/64 bytes for Qwen/Gemma/Llama.
- A rejected thread-local-owner arm used 44/40 Qwen registers; moving persistent max/denominator state to shared memory recovered the sm89 tier.
- Full workspace/all-target tests, strict all-feature Clippy, formatting, and whitespace checks passed.
- Paid GPU spend: $0.00. The existing `SMID_FUSED_DECODE_MEGAKERNEL=1` gate and paired H100/L4 campaign remain authoritative for the Gemma sm90 occupancy-versus-SFU decision.

## Next

Commit and push the single-owner online-softmax path. Continue the major-family and runtime audit, then package the accumulated projection, score-reduction, and softmax-owner changes together for the next pinned H100/L4 confidence artifact rather than rebuilding per micro-change.
