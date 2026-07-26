# request-lifecycle
kind: iteration   agent: codex   ts: 2026-07-26T21:28:38Z
files: [crates/smid-runtime/src/scheduler.rs, crates/smid-runtime/src/server.rs]

## Change

Removed the unbounded `finished_caches` map. Completed host/device KV caches now
drop as soon as the scheduler parks output. `take_finished` atomically removes
a completed request from either parked or still-running state, releases its
pages/cache, and prevents a pre-eviction blocking response from being parked a
second time.

Added explicit scheduler cancellation for queued, running, and parked requests.
The SSE drop guard now cancels early-disconnected requests instead of calling a
finished-only drain that could not remove live work.

OpenAI responses now use the loaded model ID. Every chunk in a stream shares one
completion ID, and invisible special-token deltas no longer consume the first
visible assistant-role marker.

## Why

The previous lifecycle retained every completed `RequestKvCache` forever in a
map that no response path removed. It also let a blocking handler drain a
finished-but-running request before `step()`, after which the next tick parked
the empty request again. Early SSE disconnects continued decoding because
`take_finished` correctly refused to remove unfinished work.

At large context sizes these ownership errors translate directly into
multi-gigabyte device-memory growth and declining long-lived server capacity.

## Verify

- Regression proves pre-park drains immediately release capacity and admit the
  next request without another eviction tick.
- Regression proves cancellation releases a running request and its sole page.
- `cargo test -p smid-runtime`: 52 passed.
- Runtime clippy `-D warnings`, formatting, and diff integrity pass.

## Next

Run the full workspace gate and push. Then continue request/API validation and
local model-family compatibility checks without consuming release-gate spend.
