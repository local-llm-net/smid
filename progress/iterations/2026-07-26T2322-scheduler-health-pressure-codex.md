# scheduler-health-pressure
kind: iteration   agent: codex   ts: 2026-07-26T23:22:00Z
git_sha: 07b3232
files: [crates/smid-runtime/src/cache.rs, crates/smid-runtime/src/scheduler.rs, crates/smid-runtime/src/server.rs]

## Change

Add an internally consistent scheduler snapshot and expose it as an additive
`scheduler` object on `/health`: queued, running, undrained finished requests,
KV pages used/total, page size, and token capacity. Health uses `try_lock`;
during inference it returns `scheduler.busy=true` instead of blocking.

## Why

Live latency could not be attributed to queue saturation, cache pressure, or
model execution. Awaiting the scheduler for telemetry would itself make
health checks stall through long prefill, so busy ownership must remain an
observable nonblocking state.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 462 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Scheduler regression checks allocator-backed page counts; health regression
  checks all additive capacity fields.

## Next

Make scheduler capacity configurable from the serving CLI/environment so
large-context models are not constrained by the fixed 4K-token logical
default.
