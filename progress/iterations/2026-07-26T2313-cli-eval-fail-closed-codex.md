# cli-eval-fail-closed
kind: iteration   agent: codex   ts: 2026-07-26T23:13:00Z
git_sha: 634ca03
files: [crates/smid-cli/src/main.rs]

## Change

Make `smid eval --via-server` fail on request, HTTP, response-read, JSON,
explicit server-error, missing-content, and empty-content failures. Add an
abort-on-drop task guard so the embedded evaluation server is stopped on
success and every early-return path.

## Why

The CLI previously converted these failures into empty model answers and
continued scoring them as incorrect. That could turn an infrastructure or
inference fault into a plausible but invalid MMLU accuracy result, while an
early error could also leave the embedded server task running.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 452 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Parser regressions cover malformed JSON, missing or whitespace-only
  assistant content, explicit error payloads, and non-success HTTP status.
- Task-guard regression confirms early-return cleanup aborts the server.

## Next

Audit runtime context-length enforcement and request limits so prompt plus
completion cannot exceed model capacity or trigger late cache/engine failures.
