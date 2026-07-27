# portable-schema10-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T22:37:38Z
git_sha: 9232df4
files: [dist/smid, campaigns/l1-real.yaml]

## Change

Replace the native GLIBC 2.39 L1 artifact pin with the already-published
GLIBC 2.30 portable schema-v10 release:
`artifacts/smid-binary/07/072ed1370b579d2423234ded83e5974d4f945b9158c012af9c88d5f727517ec6`.
Correct the campaign comment to account for all 24 current cases.

## Verify

- The portable artifact passed all 24/24 L1 cases locally, including BF16
  weighted/tensor-core shapes, adversarial Softmax, batched attention,
  irregular-position and linear RoPE, and fused epilogues.
- The ELF requires at most GLIBC 2.30, compatible with the Ubuntu 22.04 CUDA
  image; the previously pinned native build required GLIBC 2.39.
- Offline planning produced exactly one spot L1 job with all nine component
  tags.
- Read-only preflight found the exact artifact in bucket `smid-test`.
- Vast reported zero active instances, zero smid-labelled instances, and zero
  account volumes.
- Five compatible spot offers were available; cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance or persistent volume was provisioned.

## Next

Strict CUDA L1/L2 execution remains gated on fresh approval. Continue the
offline family audit and ensure every paid campaign pins a deployment-portable
artifact before spending.
