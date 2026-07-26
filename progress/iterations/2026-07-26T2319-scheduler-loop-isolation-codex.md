# scheduler-loop-isolation
kind: iteration   agent: codex   ts: 2026-07-26T23:19:00Z
git_sha: 1dddc69
files: [crates/smid-runtime/src/server.rs]

## Change

Move the synchronous scheduler/inference loop onto Tokio's blocking pool and
bind it to the lifetime of `serve()`. A drop guard signals the dedicated loop
to stop when the server exits or is cancelled, while a second flag check after
locking prevents one final inference tick during shutdown.

## Why

CPU reference work and synchronous CUDA launches were running directly on an
async worker thread. The detached scheduler task could also survive when an
embedded server future was aborted, continuing to consume compute and retain
model state after the listener disappeared.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 460 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Multi-threaded async regression verifies the blocking loop generates a
  request, stops on guard drop, and does not admit work queued afterward.

## Next

Replace the fixed 10 ms scheduler sleep with wake-on-enqueue notification and
an idle timeout so decode avoids artificial latency without busy-spinning.
