# exact-token-usage
kind: iteration   agent: codex   ts: 2026-07-26T22:11:00Z
git_sha: d65bacb
files: [crates/smid-runtime/src/api.rs, crates/smid-runtime/src/scheduler.rs, crates/smid-runtime/src/server.rs]

## Change

Report exact prompt, completion, and total-token usage on blocking chat
responses and on the terminal SSE chunk. Carry the scheduler's counts through
both completion paths, including stop tokens that are suppressed from text.

## Why

The benchmark already prefers server-reported `usage.completion_tokens`, but
the runtime did not expose usage. Its fallback counted non-empty SSE text
chunks, which is not equivalent to generated model tokens and can distort
throughput for multi-token decoding, stop sequences, and empty decoded pieces.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 446 passed, 1 ignored.
- `cargo test -p smid-runtime --quiet` — 62 passed.
- `cargo test -p smid-bench --quiet` — 22 passed.
- `cargo clippy -p smid-runtime -p smid-bench --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Scheduler regressions assert exact terminal counts for length and stop
  completion paths.

## Next

Make scheduler KV-page admission and growth account for the prompt as well as
generated tokens, then add long-prompt capacity regressions.
