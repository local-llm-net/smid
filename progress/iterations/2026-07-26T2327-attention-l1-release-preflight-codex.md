# attention-l1-release-preflight
kind: iteration   agent: codex   ts: 2026-07-26T23:27:00Z
git_sha: 22d477b
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build the optimized CUDA-aware CLI, execute its attention-only verifier
locally, upload the 41,392,400-byte content-addressed artifact to `smid-test`,
and pin the L1 campaign to that exact key:
`artifacts/smid-binary/99/9994ee80a0f3bdb309d2f1fbc22f9259f8ae9824d29cddf2493632072f88e52a`.

## Why

The device KV growth verifier must run from the same immutable binary that was
tested and preflighted. A stale campaign key would silently execute the
pre-growth harness and produce a misleading green result.

## Verify

- Release `component-tests kernels --only-tag kernel:attention` selected two
  cases and passed both locally.
- Read-only L1 preflight confirmed the binary in bucket `smid-test`.
- Vast reported five compatible bid/spot offers; cheapest was $0.0278/hour.
- Projected full-wall cost rounded to $0.00 with a hard selected-plan ceiling
  of $0.20.
- Account inventory had zero smid-labelled instances and no configured
  persistent volume. One unrelated active instance was not modified.
- No paid instance was provisioned.

## Next

After fresh operator approval, run exactly:
`target/release/smid orchestrate --campaign campaigns/l1-real.yaml --layer L1
--only-tag kernel:attention --confirm-spend`, monitor to terminal state, record
actual spend, and destroy/verify cleanup through the orchestrator.
