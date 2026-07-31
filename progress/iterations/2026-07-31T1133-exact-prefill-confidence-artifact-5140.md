# exact-prefill-confidence-artifact
kind: iteration   agent: codex   ts: 2026-07-31T11:33:06Z
git_sha: fdb2175949d0cac8890d796aec7e8247c9d11259
files: [campaigns/megakernel-confidence.yaml]

## Outcome

Built, validated, published, and live-preflighted the portable binary for the exact-prefill tiling confidence batch.

## Artifact

- Source: fdb2175949d0cac8890d796aec7e8247c9d11259.
- Object key: artifacts/smid-binary/93/93dd9720a2d1af99ab78a11bc1b090c6ac920186b22b885839e0fa66e53a2d3d.
- Size: 32,581,160 bytes.
- SHA-256: cc0a85ba87cf9df5834e2f0e2d20bad6fab53a528c35038175701e5f994c28cd.
- Maximum required glibc symbol: GLIBC_2.30.
- Packaged validation: L1 39/39 and L2 17/17.

## Read-only preflight

- Binary present in smid-test; no model artifact required.
- Zero active or Smid-labelled instances and zero account volumes.
- H100: two compatible offers, cheapest $1.0065/hr.
- L4: two compatible offers, cheapest $0.2022/hr.
- Projected full-wall spend $0.40; effective hard cap $3.00.
- No GPU instance was provisioned; compute spend was $0.

## Next

- The H100/L4 confidence batch is queued to measure megakernel, exact prefill K=16/K=32, and greedy-prefill boundary hypotheses together. Keep K=16 as production default until both SKU results support promotion.
