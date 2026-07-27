# exact-logits-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T10:10:36Z
git_sha: f8693a9
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 41,686,008-byte release containing exact early-stop logits
execution and its cached graph boundary, then pin L1 to:
`artifacts/smid-binary/c2/c2fd821a92766742d80f17a2325a14d24a578d6a1a93bde664ccb69ab30b0247`.

## Verify

- Six-tag release slice selected 12 cases and passed all 12 locally.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported zero active instances, zero smid-labelled instances, and zero
  account volumes.
- Five compatible spot offers were available; the cheapest was $0.0410/hour.
- Projected spend was $0.01 under the hard $0.20 selected-plan ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute the strict six-tag CUDA slice. Otherwise,
continue offline by batching prefill-ready requests without compromising
request-local KV history or first-token semantics.
