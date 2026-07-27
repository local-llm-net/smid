# cache-fit-admission-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T12:35:04Z
git_sha: 308d3bc
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 41,976,352-byte release containing cache-fit admission,
bounded starvation protection, and O(1) cache pressure accounting, then pin L1
to:
`artifacts/smid-binary/11/1197bfd376710cc58588fc94846d5b09103a5032044431d1d9e1ca72cfeb6d77`.

## Verify

- The enlarged six-tag release slice selected 13 cases and passed all 13
  locally.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported zero active instances, zero smid-labelled instances, and zero
  account volumes.
- Five compatible spot offers were available; the cheapest was $0.0422/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute the strict six-tag CUDA slice. Otherwise,
continue offline with load-focused scheduler benchmarks that quantify
head-of-line relief, queue rejection, and fairness under mixed prompt lengths.
