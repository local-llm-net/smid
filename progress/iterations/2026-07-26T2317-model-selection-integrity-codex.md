# model-selection-integrity
kind: iteration   agent: codex   ts: 2026-07-26T23:17:00Z
git_sha: 39932e6
files: [crates/smid-runtime/src/server.rs]

## Change

Require the chat-completion request's model ID to exactly match the model
loaded by the single-model runtime. Return HTTP 404 with `model_not_found`
before tokenizer, scheduler, or inference work on a mismatch.

## Why

The server previously ignored the requested model, executed whichever
artifact was loaded, and labeled the response with that artifact. A typo or
misrouted benchmark could therefore measure a different model without
invalidating the run.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 458 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Regression covers exact-match acceptance and mismatched requested/loaded
  IDs in the diagnostic.

## Next

Audit blocking and streaming request cancellation/timeouts so abandoned
clients cannot leave queued work consuming scheduler capacity.
