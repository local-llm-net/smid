# batched-sampling-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T09:54:36Z
git_sha: fca7cbc
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 41,689,816-byte release containing mixed sampled/greedy
continuous batching, then pin L1 to:
`artifacts/smid-binary/d2/d2e94e694d773d6a00b156d113cdd962bf7d2015070bf1fe44b43dc2531b968c`.

## Verify

- Six-tag release slice selected 12 cases and passed all 12 locally.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported zero active instances, zero smid-labelled instances, and zero
  account volumes.
- Five compatible spot offers were available; the cheapest was $0.0347/hour.
- Projected spend was $0.01 under the hard $0.20 selected-plan ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute the strict six-tag CUDA slice. Otherwise,
continue offline by removing the redundant trailing Argmax execution from
logits-returning passes and benchmark the reduced sampled-decode boundary.
