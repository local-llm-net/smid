# benchmark-workload-integrity
kind: iteration   agent: codex   ts: 2026-07-25T11:15:27Z
git_sha: 9f39351
files: [crates/smid-bench/src/runner.rs:211, crates/smid-bench/src/harness.rs:604]

## Change

Made benchmark execution honor `Workload.batch_size` with bounded concurrent
requests. Throughput is now aggregate generated tokens divided by measured
pass wall time, while TTFT is p50 across requests and then p50 across measured
passes. Performance requests fail hard on partial batches, malformed/truncated
SSE, zero-token responses, and a ten-minute request timeout; baseline processes
are still torn down on every failure path.

Replaced raw `data:` substring counting with an incremental SSE parser that
handles HTTP chunk boundaries, excludes role/finish/`[DONE]` events, and uses
server-reported `usage.completion_tokens` when present. Made the CPU
dose-response unit test hermetic instead of launching Docker when it happens
to be installed.

## Why

The harness declared batch-8 workloads but executed every prompt
sequentially, and averaged per-request token rates even though the
reproducibility protocol requires total output tokens / total wall time. Raw
SSE line counting also included terminal events and depended on transport
chunking. These defects could invalidate an expensive L4 comparison.

## Verify

- `cargo test -p smid-bench` — 19 passed.
- `cargo test --workspace --no-fail-fast` — 367 passed, 1 diagnostic ignored.
- `git diff --check` — clean.

## Next

Make workload selection fail hard on unknown names instead of silently falling
back to `chat-mixed`, then validate the exact Qwen2.5-7B L4 campaign with
`smid orchestrate --dry-run`. A live L4 remains operator-gated.
