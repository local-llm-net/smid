# ragged-prefill-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T10:28:13Z
git_sha: 13425bd
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 41,942,856-byte release containing ragged cross-request
prefill and its strict device verifier, then pin L1 to:
`artifacts/smid-binary/e1/e197496b81a571f134fcfeca4fe934c27ce62dddd4526c6e09167d0ec6bb8a16`.

## Verify

- The enlarged six-tag release slice selected 13 cases and passed all 13
  locally, including ragged multi-request attention.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported zero active instances, zero smid-labelled instances, and zero
  account volumes.
- Five compatible spot offers were available; the cheapest was $0.0232/hour.
- Projected spend rounded to $0.00 under the hard $0.20 selected-plan ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute the strict six-tag CUDA slice and inspect
the new one-launch ragged prefill case. Otherwise, continue offline by adding a
token-budgeted prefill batch planner to bound peak activation memory.
