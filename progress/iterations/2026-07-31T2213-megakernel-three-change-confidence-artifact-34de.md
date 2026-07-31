# megakernel-three-change-confidence-artifact
kind: iteration   agent: root   ts: 2026-07-31T22:13:53Z
files: [campaigns/megakernel-confidence.yaml,dist/smid]

## Change

Packaged the accumulated megakernel performance batch from exact pushed source `95d185085b7c365a8c42c694f25edadcbcc34e42`: coalesced warp QKV projection, cooperative attention-score reduction, and single-owner online-softmax state. Built it in the digest-pinned Rust 1.97.1 Bullseye builder, validated the exported artifact, published it content-addressed to the scoped `smid-test` bucket, and repinned `megakernel-confidence` to the exact source/artifact pair.

## Verify

- Portable binary: 32,671,464 bytes; SHA-256 `832dc65715e2a9c43a0e9df62a6a05bd68fdd77060bbed25cfba77709bb05120`; stripped x86-64 ELF; maximum GLIBC requirement 2.30; `smid 0.1.0`.
- Binary object: `artifacts/smid-binary/18/18915d1e5856ca752bac6452a3f71c9acdaa185def7e21e42c7f9ac62232e1f3`; repeat upload returned already-present with the exact byte size.
- The artifact itself passed L1 42/42 and L2 17/17 through CPU fallback on this non-GPU host.
- Campaign parser tests 9/9 and the batched confidence onstart test passed.
- Offline dry-run expands exactly two jobs: H100 SXM and L4.
- Read-only preflight found the exact binary, no model requirement, no persistent volumes, zero active Vast instances, two compatible H100 offers, and two compatible L4 offers.
- Cheapest observed H100 was $1.0065/hour; cheapest L4 was $0.2681/hour. Projected full-wall spend was $0.42 under the selected-plan hard ceiling of $3.00.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Commit and push the exact campaign pin. Keep the paired confidence experiment behind the explicit spend gate, then continue the product-completeness audit and batch the next meaningful source changes before another artifact refresh.
