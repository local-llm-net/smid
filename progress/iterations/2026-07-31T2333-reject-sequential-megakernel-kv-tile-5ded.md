# reject-sequential-megakernel-kv-tile
kind: iteration   agent: root   ts: 2026-07-31T23:33:53Z
files: [docs/development/progress-analysis.md:222,docs/development/gpu-learning-batches.md:57]

## Change

Tested and rejected a sequential K/V shared-cache tile for the full decode megakernel. The prototype loaded K, finalized all tile scores, overwrote the same shared allocation with V, and accumulated values. It preserved global load counts and cut one `16 * head_dim` float tile, but required a fifth barrier and increased ptxas register tiers enough to reduce theoretical residency on important shapes. The kernel was restored to simultaneous K/V staging; the negative boundary is documented to prevent repetition.

## Verify

- CUDA 12.6 compiled all six generated cases for both `sm_89` and `sm_90` with zero spills.
- The prototype reduced shared memory substantially (Qwen 2: 25,272 to 17,080 bytes; Gemma 3: 43,744 to 27,360), but raised registers on several important paths: Llama 3 `sm_89` 40 to 48 and `sm_90` 32 to 40; Gemma 3 `sm_89` 54 to 64 and `sm_90` 32 to 40; Qwen 3 `sm_89` 47 to 58.
- Those increases can reduce resident-block counts while the extra synchronization adds fixed work, so the shared-memory saving does not justify promotion without a shape-specific silicon win.
- After restoration, `cargo test -p smid-codegen-cuda` passed 88/88; formatting and diff checks passed; the only retained changes are the recorded learning.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Commit and push the rejected-prototype evidence. Audit the projection phase for launch geometry and tail-work inefficiencies that do not lengthen live ranges, then batch only validated candidates into the next H100/L4 campaign artifact.
