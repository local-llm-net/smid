# token-budgeted-chunked-prefill
kind: iteration   agent: codex   ts: 2026-07-27T10:35:26Z
git_sha: 5ce6ebc
files: [crates/smid-runtime/src/engine.rs, crates/smid-runtime/src/scheduler.rs, crates/smid-runtime/src/server.rs, crates/smid-cli/src/main.rs]

## Change

Cap aggregate prompt rows per model pass with cache-preserving ragged chunks.
The fair rotating planner fills each pass up to its token budget, continues
oversized individual prompts across passes, carries exact absolute positions,
and returns only each request's final logits row.

Expose `--max-prefill-tokens-per-pass` on `smid serve`, default it to 2048,
validate it, log it, and publish it in scheduler health telemetry. Any failed
chunk round rolls every request cache back to its state before the first round;
the per-token fallback remains bounded and samples only the final prompt row.

## Verify

- A direct planner regression proves every round is at or below the budget,
  consumes the full budget while enough work remains, makes bounded progress,
  and rotates across more active requests than available row slots.
- Two unequal requests chunked under a two-row limit exactly match isolated
  prefill logits and request-local K/V histories.
- Mixed sampled/greedy prefill and a single oversized prompt both pass with a
  one-token model-pass limit while preserving first-token semantics.
- Serve configuration rejects a zero limit and health exposes the effective
  default.
- Full workspace tests passed, including all 84 runtime tests and the
  pre-existing single ignored component test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.

## Next

Build, upload, and pin the refreshed release; repeat the enlarged 13-case local
slice and read-only L1 preflight. Then profile chunk-size sensitivity on
approved hardware before changing the conservative 2048-token default.
