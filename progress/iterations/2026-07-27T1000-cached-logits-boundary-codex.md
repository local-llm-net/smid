# cached-logits-boundary
kind: iteration   agent: codex   ts: 2026-07-27T10:00:43Z
git_sha: 2b794c3
files: [crates/smid-runtime/src/engine.rs]

## Change

Resolve and store the exact logits producer node in every compiled Engine.
Single decode, batched decode, and prefill now read this immutable boundary
directly instead of walking the model graph on every logits request.

## Why

Sampled generation invokes the logits path once per token. The boundary cannot
change after compilation, so repeated reverse graph searches were avoidable
host-side work in the decode loop.

## Verify

- The soft-capped graph regression confirms the compiled cache resolves to the
  post-head transform and all logits paths retain exact results.
- The malformed-engine scheduler regression still fails terminally rather than
  masking the missing logits boundary.
- Full workspace tests passed, including all 81 runtime tests and the
  pre-existing single ignored test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.

## Next

Rebuild and pin the release artifact, repeat the local six-tag slice and
read-only preflight, then audit prefill admission for cross-request batching.
