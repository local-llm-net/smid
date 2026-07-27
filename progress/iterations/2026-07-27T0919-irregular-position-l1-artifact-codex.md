# irregular-position-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T09:19:00Z
git_sha: 9dfc6c4
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 41,630,208-byte continuous-batching release, then pin:
`artifacts/smid-binary/e2/e28a1787157ae3dfe4605956ba65b9444aa7ae7147b971671ff5402ac84bb3ef`.

## Verify

- Six-tag local release slice selected 12 cases and passed all 12.
- Read-only preflight passed: artifact present, zero active instances, zero
  smid-labelled instances, and no volumes.
- Five spot offers were compatible; cheapest was $0.0313/hour.
- Projected spend was $0.01 under the hard $0.20 selected-plan ceiling.
- No instance was provisioned.

## Next

With fresh approval, run the six-tag strict CUDA slice and validate both
irregular-position RoPE and reusable batched metadata before benchmarking.
