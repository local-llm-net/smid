# admission-backpressure-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T11:09:58Z
git_sha: d5528a7
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 41,956,640-byte release containing bounded request
admission and scheduler pressure telemetry, then pin L1 to:
`artifacts/smid-binary/b5/b5a37520357c40294dc05e16f5011f1eaa4ce0a0e7ad3779da3fe1302dd6e987`.

## Verify

- The enlarged six-tag release slice selected 13 cases and passed all 13
  locally.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported one active account instance but zero smid-labelled instances;
  the unrelated instance was left untouched.
- No persistent account volumes were present or configured for the campaign.
- Five compatible spot offers were available; the cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute the strict six-tag CUDA slice. Otherwise,
continue offline with prompt-aware admission ordering so a cache-blocked head
request cannot stall smaller work.
