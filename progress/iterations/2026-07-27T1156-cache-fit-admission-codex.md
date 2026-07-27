# cache-fit-admission
kind: iteration   agent: codex   ts: 2026-07-27T11:56:16Z
git_sha: f82dafc
files: [crates/smid-runtime/src/cache.rs, crates/smid-runtime/src/scheduler.rs, crates/smid-runtime/src/server.rs]

## Change

Remove KV-cache head-of-line blocking during request admission. When the queue
head needs more pages than are currently free, the scheduler may admit a later
prompt that fits, keeping otherwise-idle cache and batch capacity productive.
After eight such admissions, bypassing stops until the head request can reserve
its pages, preventing an endless stream of small prompts from starving a large
one.

Expose the cumulative cache-fit bypass count in scheduler health. Maintain
allocated/free page counts inside `PagedKvCache` so each fit decision is O(1)
instead of rescanning the full page table; atomic multi-page allocation still
verifies and claims the concrete free page indices.

## Verify

- With one of two cache pages occupied, a two-page head prompt remains queued
  while a later one-page prompt enters the batch.
- Under a continuous stream of one-page prompts, exactly eight bypasses occur;
  the ninth waits, and the blocked two-page request is admitted first as soon
  as both pages become free.
- The page allocator preserves exact used/free counts across atomic allocation,
  free, duplicate free, and reuse.
- Health publishes the cumulative admission-bypass counter.
- Full workspace tests passed, including all 89 runtime tests and the
  pre-existing single ignored component test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.

## Next

Build, upload, and pin the refreshed release; repeat the 13-case local kernel
slice and read-only L1 preflight. Then make the bypass threshold configurable
only if production traces show a workload-specific fairness/utilization trade.
