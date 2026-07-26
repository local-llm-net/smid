# active-decode-cadence
kind: iteration   agent: codex   ts: 2026-07-26T23:20:00Z
git_sha: c3baacc
files: [crates/smid-runtime/src/server.rs]

## Change

Sleep the blocking scheduler loop only when no batch is runnable. Active
batches immediately advance to the next token after yielding the OS thread,
while Tokio's fair mutex still gives queued HTTP handlers lock access.

## Why

The fixed 10 ms sleep ran after every generation step and imposed an
artificial ceiling near 100 tokens/second even if model inference was faster.
It also inflated every multi-token latency measurement independently of
kernel performance.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 461 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- A 50-step stub decode completes within 200 ms; the old fixed sleep alone
  required approximately 500 ms.

## Next

Add wake-on-enqueue notification to remove the remaining up-to-10 ms idle
polling delay from time-to-first-token without busy-spinning.
