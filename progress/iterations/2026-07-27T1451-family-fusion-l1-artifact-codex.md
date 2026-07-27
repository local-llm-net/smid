# family-fusion-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T14:51:09Z
git_sha: 27d8829
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 42,118,304-byte release containing pattern-specific
MatMul+Elementwise and MatMul+Bias execution health, then pin L1 to:
`artifacts/smid-binary/ea/ea0347ff93cdc63c8e38824daf61e238e36ebbba8a9aa145a7e7cfa91f41d4d3`.

## Verify

- The local six-tag fallback slice selected 14 cases and passed all 14.
- This host lacks `nvcc` and an NVIDIA device, so this is not strict hardware
  validation.
- Read-only preflight found the exact artifact in bucket `smid-test`.
- Vast reported zero active instances, zero smid-labelled instances, and zero
  persistent volumes.
- Five compatible spot offers were available; cheapest was $0.0422/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute this exact strict CUDA slice and require
both fused-SiLU and fused-Bias cases to increment their pattern-specific
counters. Keep all paid L4 fusion flags off until that proof is green.
