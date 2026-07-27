# fused-bias-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T13:50:12Z
git_sha: ec11c25
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 42,063,096-byte release containing executable f32 and
BF16-WMMA MatMul+Bias fusion, then pin L1 to:
`artifacts/smid-binary/35/3539c6c93d4e31377a12b86cc01dcf992e18564954974deaeadadcd30e3ba868`.

## Verify

- The strict six-tag release slice selected 13 cases and passed all 13 locally.
- Offline campaign planning produced exactly one selected L1 job.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported zero active instances and zero smid-labelled instances.
- No persistent account volumes were present or configured for the campaign.
- Five compatible spot offers were available; the cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, validate the strict CUDA slice and a Qwen serve
lane, requiring correct output plus a fused MatMul+Bias first-fire log.
Otherwise continue offline with broader model-family component coverage and
static launch-topology accounting.
