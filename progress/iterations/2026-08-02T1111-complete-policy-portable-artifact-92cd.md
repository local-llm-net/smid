# complete-policy-portable-artifact
kind: iteration   agent: root   ts: 2026-08-02T11:11:23Z
files: [campaigns/megakernel-confidence.yaml:28]

## Change

Built, validated, uploaded, and pinned the complete confidence-policy consumer from exact pushed source `c19f260781a6ec08935f114ff205d84e80bd463c`. This artifact can consume all paired confidence outcomes: per-family/per-batch decode megakernel, exact-prefill K=32, packed BF16 GEMV, and indexed greedy prefill.

## Verify

- Binary: 33,131,944 bytes; SHA256 `2f3c4dae251d07be56a0ffcf7c9f910da6c8543e7925d3469b40ac69b9b0c3f6`; ELF BuildID `cdf4d3b190dfc0dd48c2fce97be0a5d3a3ac1cc7`; maximum required glibc `2.30`.
- Packaged L1: 44/44; packaged L2: 17/17.
- Uploaded key: `artifacts/smid-binary/92/9293956828ee1ea241fb2feb3ef31397025e003b8abad9d1f3d08fbaee17b34c`.
- Offline plan: exactly H100 SXM 80GB plus L4 24GB.
- Read-only preflight: artifact present; 0 SMID-labelled instances; no configured persistent volume; 3 H100 and 2 L4 offers; projected full-wall spend $0.35; selected-plan ceiling $3.00; campaign ceiling $20.00.
- Paid GPU spend: $0.00; no instance or volume provisioned.

## Next

Execute the pinned two-SKU confidence batch only through the explicit spend gate, retain all schema-v2 cells, compile `smid.runtime-policy.v1`, and use the resulting enabled/baseline map to choose the next performance batch.
