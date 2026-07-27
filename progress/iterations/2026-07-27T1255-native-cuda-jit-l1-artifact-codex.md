# native-cuda-jit-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T12:55:54Z
git_sha: 08b1374
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 41,991,728-byte release containing device-native CUDA JIT
architecture selection and health telemetry, then pin L1 to:
`artifacts/smid-binary/bf/bfae5a7f799fba643eb4ee6c41bedbd3a67e188d731e43c3d03ec4393c023fe5`.

## Verify

- The enlarged six-tag release slice selected 13 cases and passed all 13
  locally.
- The strengthened BF16 WMMA plus batched-helper module compiled warning-free
  to both `sm_80` and `sm_90` PTX under CUDA 12.6.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported zero active instances, zero smid-labelled instances, and zero
  account volumes.
- Five compatible spot offers were available; the cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, run an H100/H200 serve or benchmark lane and
require `/health.cuda_arch == "sm_90"` before accepting performance results.
Otherwise continue offline by wiring the selected matmul backend/tile
configuration into executable runtime dispatch rather than telemetry only.
