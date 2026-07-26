# release-readiness-health
kind: iteration   agent: codex   ts: 2026-07-26T21:30:24Z
files: [crates/smid-runtime/src/server.rs, crates/smid-cli/src/main.rs]

## Change

Expanded `/health` with additive readiness evidence: loaded model ID, engine
readiness, execution target (`cuda`, `cpu`, or `stub`), kernel count, tokenizer
readiness, chat-template readiness, and whether production assets are required.
The existing `status: ok` field is preserved.

The L4 host-side health waiter now parses this payload and proceeds only when a
real engine is CUDA-backed and both tokenizer and chat template are ready. Its
timeout error includes the last health payload for offline diagnosis. Local
evaluation retains a non-release mode that accepts CPU readiness.

## Why

An HTTP 200 only proved that a listener existed. Release telemetry needs direct,
machine-checkable evidence that the process about to consume benchmark budget
is the intended CUDA model with the complete input pipeline.

## Verify

- Regression covers additive stub/readiness health fields.
- `cargo test -p smid-runtime`: 52 passed.
- Nine L3/L4 onstart contract tests pass.
- Workspace clippy `-D warnings`, formatting, and diff integrity pass.
- No provisioning or paid compute was used.

## Next

Run the full workspace gate and push. Continue OpenAI request validation and
local model-family coverage before asking for any new L4 release-gate run.
