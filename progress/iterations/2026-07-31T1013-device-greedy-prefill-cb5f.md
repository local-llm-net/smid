# device-greedy-prefill
kind: iteration   agent: dipankar   ts: 2026-07-31T10:13:10Z
files: [crates/smid-runtime/src/engine.rs:4521,crates/smid-runtime/src/scheduler.rs:658]

## Outcome

Removed full-vocabulary device-to-host transfers from greedy prefill while
preserving sampled-request behavior and request-local KV state.

## Implementation

- Added batched and chunked greedy prefill engine entry points that execute
  through the trailing ArgMax.
- Ragged GPU prefill now transfers one token index per processed prompt row
  instead of one complete vocabulary row per request; only each request's
  final token is retained.
- Single-request greedy prefill uses the same token-only path.
- Mixed sampled/greedy batches retain logits because per-request temperature,
  top-k, top-p, and RNG policy still require them.
- Error handling restores pristine caches and retains the existing per-token
  fallback.

## Validation

- Added direct batched and chunked greedy parity checks alongside isolated
  logits and exact KV-history assertions.
- Runtime suite passed: 108/108.
- Full workspace tests passed.
- Strict workspace Clippy passed.
- Formatting and diff checks passed.
