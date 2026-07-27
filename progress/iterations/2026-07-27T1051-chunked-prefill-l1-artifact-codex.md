# chunked-prefill-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T10:51:31Z
git_sha: 74baef3
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 41,974,760-byte release containing token-budgeted,
cache-preserving ragged prefill, then pin L1 to:
`artifacts/smid-binary/c5/c5c616e510788b66616e7cae0c5c2da3a0b12cf8558e7ffc6764bf716264fcf1`.

## Verify

- The enlarged six-tag release slice selected 13 cases and passed all 13
  locally.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported zero active instances, zero smid-labelled instances, and zero
  account volumes.
- Five compatible spot offers were available; the cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute the strict six-tag CUDA slice and profile
chunk-size sensitivity. Otherwise, continue offline with admission backpressure
and queue telemetry so the scheduler can bound aggregate resident KV memory.
