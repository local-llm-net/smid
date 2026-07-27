# admission-backpressure
kind: iteration   agent: codex   ts: 2026-07-27T11:06:00Z
git_sha: ef53851
files: [crates/smid-runtime/src/scheduler.rs, crates/smid-runtime/src/server.rs, crates/smid-cli/src/main.rs]

## Change

Bound the scheduler admission queue at 256 requests by default and expose
`smid serve --max-queued-requests` for deployment-specific tuning. Admission
checks and insertion occur under the same scheduler lock; a full queue now
returns an OpenAI-style HTTP 429 `server_overloaded` response with
`Retry-After: 1` instead of retaining another prompt.

Extend scheduler health telemetry with queued prompt tokens, queue capacity,
cumulative overload rejections, live per-request KV rows, and device KV row
capacity. Counters use saturating arithmetic and distinguish logical page
reservation from model-cache residency.

## Verify

- A bounded-admission regression fills a two-request queue, observes atomic
  rejection, proves the rejected request consumes no ID, frees one slot, and
  successfully admits the next request.
- Queue telemetry reports the exact five retained prompt tokens and the
  monotonic rejection count.
- Cache telemetry reports request-level live rows without multiplying by the
  number of layers.
- The HTTP path returns 429 with `Retry-After: 1` and does not grow the full
  queue.
- Zero queue capacity is rejected during serve configuration.
- Full workspace tests passed, including all 87 runtime tests and the
  pre-existing single ignored component test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.

## Next

Build, upload, and pin the refreshed release; repeat the 13-case local kernel
slice and read-only L1 preflight. Then continue offline with prompt-aware
admission ordering so a cache-blocked head request cannot stall smaller work.
