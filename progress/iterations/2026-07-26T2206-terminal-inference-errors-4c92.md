# terminal-inference-errors
kind: iteration   agent: codex   ts: 2026-07-26T22:06:17Z
files: [crates/smid-runtime/src/scheduler.rs, crates/smid-runtime/src/server.rs]

## Change

Replaced synthetic `[err_N]>` token substitution with explicit terminal
inference errors. Prefill, per-token prefill fallback, sampled decode, greedy
decode, and batched-decode fallback failures now finish the affected request
without incrementing its token count or adding model text.

Completed scheduler output carries an optional diagnostic. Blocking HTTP calls
convert it to a structured server error; SSE emits a structured error event
followed by `[DONE]`. Failed requests still use the normal terminal eviction,
page release, and KV-cache cleanup path.

## Why

An engine failure previously copied the input token forward, formatted an
`[err_N]>` placeholder, and returned HTTP 200. Benchmarks could therefore score
runtime faults as low-quality model output, while clients saw fabricated text
and a nominally successful completion.

## Verify

- Decode regression removes the model input from an executable module, then
  proves the request finishes as `error`, emits no Token/Done success event,
  streams one Error event, and exposes the diagnostic when drained.
- Prefill regression proves both vector prefill and per-token fallback failure
  are terminal with no generated output.
- `cargo test -p smid-runtime`: 62 tests (focused and full runtime suites pass).
- Runtime clippy `-D warnings`, formatting, and diff integrity pass.

## Next

Run the full workspace gate and push. Then audit benchmark scoring so transport
or inference error responses cannot be counted as valid generations.
