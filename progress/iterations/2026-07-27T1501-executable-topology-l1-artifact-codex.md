# executable-topology-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T15:01:36Z
git_sha: 4d9a190
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 42,118,552-byte release containing authoritative
executable fusion topology, then pin L1 to:
`artifacts/smid-binary/b7/b7a196f3dcffe14c4cd6888e42325bdfe6b0b7c9fcf70e647c85d99b71a9905d`.

## Verify

- The local six-tag fallback slice selected 14 cases and passed all 14.
- This host lacks `nvcc` and an NVIDIA device, so this is not strict hardware
  validation.
- Read-only preflight found the exact artifact in bucket `smid-test`.
- Vast reported one active account instance but zero smid-labelled instances;
  the unrelated instance was not modified.
- No persistent account volumes were present or configured for this campaign.
- Five compatible spot offers were available; cheapest was $0.0313/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute strict CUDA L1 using this exact artifact.
Until then, continue offline model-family and performance-contract work while
leaving unrelated account compute untouched.
