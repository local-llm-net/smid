# packed-gemv-confidence-artifact
kind: iteration   agent: root   ts: 2026-08-01T11:10:19Z
files: [campaigns/megakernel-confidence.yaml:1,dist/smid]

## Change

Built and published the portable campaign binary from exact pushed source `af035da9a4f3298b3d55542aa0968641ef894084`, then repinned `megakernel-confidence` to the corresponding scoped content-addressed object. The two architecture-level jobs now carry the packed BF16 GEMV implementation and collect its attention/MLP paired A/B alongside the existing megakernel, exact-prefill, and indexed-prefill experiments.

## Verify

- Portable binary: 32,739,432 bytes; SHA-256 `7e07a66dd0c155ac92f39ed95f5fa69d3ac007247b071e63197f881d14c3cbcf`; stripped x86-64 ELF; BuildID `a5a6e2184331037d054ca0e5d43fbbcd734c3000`; maximum GLIBC requirement 2.30; `smid 0.1.0`.
- Scoped binary object: `artifacts/smid-binary/d7/d77d7398e8ee336a50db61a75a5ea5f5bd81bfc89f53eef23ad9e48a72ae2f44`; repeat upload returned already-present with the exact 32,739,432-byte size.
- The exported artifact passed its packaged L1 suite 44/44 and L2 real-family suite 17/17 through CPU fallback on this non-GPU host.
- Campaign parser tests passed 9/9 and the confidence onstart batching contract passed.
- Offline dry-run expands exactly two jobs: H100 SXM and L4.
- Read-only live preflight found the exact binary, no model requirement, zero active Vast instances, zero smid-labelled instances, and zero account volumes. It found two compatible H100 offers and two compatible L4 offers.
- Cheapest observed H100 offer was two GPUs at $1.7802/hour; cheapest L4 was one GPU at $0.2689/hour. Projected full-wall spend was $0.68 under the selected-plan hard ceiling of $3.00.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Commit and push the exact campaign pin. Keep paid provisioning behind `--confirm-spend`; when the intentional confidence batch runs, one H100 job and one L4 job should amortize all four A/B hypotheses and strict L1/L2 checks. Meanwhile continue implementing the next model-family performance boundary so subsequent source changes can be accumulated into a later artifact rather than rebuilding per micro-change.
