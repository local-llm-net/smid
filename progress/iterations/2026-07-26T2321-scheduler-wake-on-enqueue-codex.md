# scheduler-wake-on-enqueue
kind: iteration   agent: codex   ts: 2026-07-26T23:21:00Z
git_sha: 107e215
files: [crates/smid-runtime/src/server.rs]

## Change

Replace idle scheduler polling with a race-safe epoch plus condition variable.
Chat enqueue notifies the dedicated scheduler thread immediately, and server
shutdown notifies it as part of the lifecycle guard. A one-second timeout
remains only as a defensive heartbeat.

## Why

After removing active decode sleeps, an idle request could still wait up to
10 ms for the next poll and the server woke 100 times per second with no work.
The epoch snapshot prevents notifications racing between queue inspection and
the blocking wait from being lost.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 462 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Idle-loop regression waits until the scheduler is sleeping, enqueues and
  notifies, then observes completion within 100 ms despite a 1 s heartbeat.

## Next

Expose scheduler queue/running/cache pressure in health or metrics so live
performance runs can distinguish inference saturation from transport latency.
