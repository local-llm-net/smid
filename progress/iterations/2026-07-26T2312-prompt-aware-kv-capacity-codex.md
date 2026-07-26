# prompt-aware-kv-capacity
kind: iteration   agent: codex   ts: 2026-07-26T23:12:00Z
git_sha: dc5819b
files: [crates/smid-runtime/src/cache.rs, crates/smid-runtime/src/scheduler.rs]

## Change

Reserve scheduler KV pages for the full encoded prompt at admission and grow
the reservation against prompt plus generated tokens. Add atomic multi-page
allocation so failed reservations leave capacity unchanged. Reject prompts
that can never fit instead of leaving them at the queue head indefinitely.

## Why

The scheduler previously admitted every request with one logical page and
counted only completion tokens during growth. Long prompts could therefore
overcommit configured cache capacity, while an impossible prompt could wait
forever and block every request behind it.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 450 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- New regressions cover atomic allocation failure, multi-page admission,
  prompt-aware growth, and oversized-prompt queue liveness.

## Next

Audit standalone CLI evaluation transport handling so HTTP and response-schema
failures cannot silently become wrong answers or misleading accuracy scores.
