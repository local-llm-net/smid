# packed-fused-gemv-confidence-artifact
kind: iteration   agent: root   ts: 2026-08-01T17:09:21Z
git_sha: fc9744efd8eea47734fd8b36cbd8141f47b141c7
files: [campaigns/megakernel-confidence.yaml:1]

## Change

Built and published the portable campaign binary from exact pushed source `fc9744efd8eea47734fd8b36cbd8141f47b141c7`, then repinned `megakernel-confidence` to the corresponding scoped content-addressed object. The two architecture jobs now carry both the production fused packed-BF16 dispatch and a paired scalar/packed matrix spanning standalone attention, standalone MLP, fused SiLU-MLP, and fused GQA-QKV. The full confidence runtime also enables `SMID_PACKED_BF16_GEMV=1` so L1/L2 exercise the candidate beyond the internal A/B.

## Verify

- Portable binary: 32,796,392 bytes; SHA-256 `e93518d179e8e5a6f2a01d1bfeb602ae9221d6ad3ee99d43d45d7c6bb6296268`; stripped x86-64 ELF; BuildID `b89d11f633304719773fac2bfd6385ac1012ca62`; maximum GLIBC requirement 2.30; `smid 0.1.0`.
- Scoped binary object: `artifacts/smid-binary/4c/4c21f5b0f2451a0cf4b938315625eb750ba366bdf229907c0aca7ebb59137a93`; repeat upload returned already-present with the exact 32,796,392-byte size.
- The exported artifact passed its packaged L1 suite 44/44 and L2 real-family suite 17/17 through CPU fallback on this non-GPU host.
- Campaign parser tests passed 9/9 and the confidence onstart batching contract passed.
- Offline dry-run expands exactly two jobs: H100 SXM and L4.
- Read-only live preflight found the exact binary, no model requirement, zero active Vast instances, zero smid-labelled instances, and zero account volumes. It found three compatible H100 offers and two compatible L4 offers.
- Cheapest observed H100 was one GPU at $1.0022/hour and cheapest L4 was one GPU at $0.2015/hour. Projected full-wall spend was $0.40 under the selected-plan hard ceiling of $3.00.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Commit and push the exact artifact pin. Keep paid provisioning behind `--confirm-spend`; the prepared H100/L4 batch now amortizes strict L1/L2 validation and four packed-GEMV topology measurements together. Continue at the next high-impact kernel boundary and accumulate another meaningful source batch before republishing.
