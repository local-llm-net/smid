# model-aware-scheduler-capacity
kind: iteration   agent: codex   ts: 2026-07-26T23:23:00Z
git_sha: 2f6ead1
files: [crates/smid-runtime/src/scheduler.rs, crates/smid-runtime/src/server.rs, crates/smid-cli/src/main.rs]

## Change

Expand default logical KV capacity to at least one full declared model context
window. Add validated `smid serve` overrides for maximum batch size, total KV
cache tokens, and default completion tokens. Use the configured completion
default during context validation and expose all policy values through health.

## Why

The fixed 256×16-page default capped every model at 4,096 logical tokens even
when its compiled RoPE declared 32K or more. That made valid long-context
requests fail at scheduler admission and left operators no supported way to
trade concurrency against cache footprint.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 464 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Regressions verify 32K context expands to 2,048×16 pages, overrides round
  token capacity up to whole pages, and zero-valued policies fail startup.

## Next

Audit device KV allocation: it currently preallocates the full model context
per admitted request, so high batch counts can consume memory far beyond the
logical page reservation.
