# exact-logits-boundary
kind: iteration   agent: codex   ts: 2026-07-27T09:59:03Z
git_sha: 5c5b68f
files: [crates/smid-runtime/src/engine.rs]

## Change

Add an executor stop boundary and make single-token decode, batched decode, and
multi-token prefill logits paths return immediately after the node that
directly produces the trailing Argmax input.

## Why

The observer-based paths copied the LM-head output but still executed a
discarded Argmax. They also assumed the last MatMul was the final logits
tensor, which omitted post-head transforms used by model families such as
Gemma logit soft-capping.

## Verify

- A soft-capped test graph returns transformed logits for single decode,
  batched decode, and prefill while greedy decode retains the same token IDs.
- The execution-boundary observer records Gather, MatMul, and SoftCap only,
  proving the trailing Argmax does not execute.
- Full workspace tests passed, including all 81 runtime tests and the
  pre-existing single ignored test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.

## Next

Cache the resolved logits boundary in the compiled engine, then audit
continuous-batch admission and prefill scheduling for the next avoidable
per-request model replay.
