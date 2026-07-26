# lossless-stream-delivery
kind: iteration   agent: codex   ts: 2026-07-26T22:02:12Z
files: [crates/smid-runtime/src/scheduler.rs, crates/smid-runtime/src/server.rs]

## Change

Replaced the fixed 64-item streaming channel plus lossy `try_send` calls with a
request-lifetime unbounded event channel. The synchronous scheduler can now
deliver every generated token and terminal event even when the HTTP consumer
temporarily reads more slowly than inference.

The queue remains bounded in practice by the validated request context/token
limit, and the existing SSE drop guard cancels generation immediately when the
receiver disconnects.

## Why

The scheduler cannot await bounded-channel capacity inside its synchronous
generation tick. After 64 unread events, `try_send` returned `Full`; the result
was ignored, tokens disappeared from SSE, and the client still received a
successful terminal chunk. Silent output corruption is worse than bounded
request-lifetime buffering.

## Verify

- Regression generates 100 tokens before reading the receiver and observes all
  100 token events plus the Done event. This deterministically fails on the old
  64-slot channel.
- `cargo test -p smid-runtime`: 60 passed.
- Runtime clippy `-D warnings`, formatting, and diff integrity pass.

## Next

Run the full workspace gate and push. Continue benchmark evidence and
operational observability work without paid compute.
