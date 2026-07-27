# fused-bias-contract-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T14:03:27Z
git_sha: c190f37
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 42,066,512-byte release containing the executable
multi-resource fused MatMul+Bias L1 contract, then pin L1 to:
`artifacts/smid-binary/9b/9bc42aa5091e3547aeacc1a2b62a53ac858c14714750d6b9ffbf2d40e9269cd2`.

## Verify

- The strict six-tag release slice selected 14 cases and passed all 14 locally.
- Offline campaign planning produced exactly one selected L1 job.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported zero active instances and zero smid-labelled instances.
- No persistent account volumes were present or configured for the campaign.
- Five compatible spot offers were available; the cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute this strict CUDA slice: the new case must
prove both WMMA and fused-launch counters while matching the learned-bias
reference. Otherwise continue offline with model-family topology coverage.
