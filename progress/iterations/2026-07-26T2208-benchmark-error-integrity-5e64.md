# benchmark-error-integrity
kind: iteration   agent: codex   ts: 2026-07-26T22:08:41Z
files: [crates/smid-bench/src/runner.rs]

## Change

Benchmark SSE parsing now recognizes structured server-error events and aborts
even if partial content arrived first. Non-streaming completion parsing requires
a present, non-empty assistant content field.

MMLU transport, HTTP, schema, and inference failures now invalidate both Smid
and baseline measurements. They are no longer logged and converted into wrong
answers or a zero score inside an otherwise successful `RunResult`.

## Why

After runtime failures became explicit, the benchmark client still ignored SSE
error objects and accepted the following `[DONE]` event. MMLU also treated every
failed request as an incorrect answer. Both paths could turn infrastructure or
engine faults into plausible quality/performance telemetry.

## Verify

- Regression proves an SSE error after partial content is rejected.
- Regression proves missing/empty assistant content is rejected.
- `cargo test -p smid-bench`: 22 passed.
- Benchmark clippy `-D warnings`, formatting, and diff integrity pass.

## Next

Run the full workspace gate and push. Then harden the standalone evaluation
path and review token-count/usage accuracy for throughput reporting.
