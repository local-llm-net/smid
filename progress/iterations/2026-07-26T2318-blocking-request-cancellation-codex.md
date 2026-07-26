# blocking-request-cancellation
kind: iteration   agent: codex   ts: 2026-07-26T23:18:00Z
git_sha: 750f3d7
files: [crates/smid-runtime/src/server.rs]

## Change

Apply request cleanup-on-drop to blocking chat completions as well as streams,
so a disconnected client cancels its queued or running scheduler request.
Disarm only after completed output is drained. Also close a stream cleanup
race by marking the guard drained after it acquires the scheduler lock.

## Why

Dropping a blocking response future previously left generation running and
eventually parked an output forever. Repeated client timeouts could consume KV
capacity and grow completed state without any consumer. The early drained flag
could similarly suppress the drop fallback if cancellation occurred while
waiting for the scheduler lock.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 459 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Async regression drops a response guard and verifies its queued request is
  removed within a bounded timeout.

## Next

Audit server-level request timeouts and scheduler-loop blocking behavior under
long prefill so one request cannot starve health checks or unrelated clients.
