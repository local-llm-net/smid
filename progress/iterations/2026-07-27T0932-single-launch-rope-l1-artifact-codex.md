# single-launch-rope-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T09:32:00Z
git_sha: c95e033
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 41,643,600-byte single-launch explicit-position release,
then pin L1 to:
`artifacts/smid-binary/c3/c39a90e9991202c2a2c202e9cd0b77e6954cc50ae8335c692ccead627d4609f2`.

## Verify

- Six-tag local release slice selected 12 cases and passed all 12.
- Read-only preflight passed with the exact artifact present.
- Five spot offers were compatible; cheapest was $0.0313/hour.
- Projected spend was $0.01 under the hard $0.20 ceiling.
- One unrelated instance was active; zero were smid-labelled.
- No volume existed and no instance was provisioned.

## Next

After fresh approval, run the strict six-tag CUDA slice and use its exact
result to drive the next performance/correctness iteration.
