# read-only-campaign-preflight
kind: iteration   agent: codex   ts: 2026-07-25T21:17:40Z
git_sha: adc58e0
files: [crates/smid-cli/src/main.rs,crates/smid-cli/src/vastai_provider.rs,crates/vastai-client/src/client.rs,docs/development/autonomous-loop.md,docs/development/vastai-workflow.md]

## Change

- Added `smid orchestrate --preflight`, a read-only live readiness gate that conflicts with both `--dry-run` and `--confirm-spend`.
- Added Vast account instance inventory and fail-closed review when a smid-labelled instance is already active.
- Reused one marketplace-query builder for preflight and live provisioning, including volume machine affinity and market-specific price ceilings.
- Reports artifact presence, account volumes, compatible offer count/price, projected full-wall spend, and hard selected-plan ceiling.
- Updated the autonomous-loop and Vast workflow documentation to match the wired provider and actual POST search contract.

## Why

Manual scripts could drift from production filters and were easy to omit. The campaign needed one reproducible zero-spend command that proves storage locality, detects surprise paid resources, validates volume ownership, prices the exact live query, and cannot be combined with provisioning.

## Verify

- Live read-only L4 preflight: `smid-test` binary/model present; 1 active non-smid instance; 0 smid-labelled instances; 0 volumes; 2 compatible on-demand H100 SXM offers; cheapest observed $3.5271/hour; projected two-job full-wall spend $7.05; hard selected-plan ceiling $20.
- `--preflight --confirm-spend` rejected by argument parsing before any API call.
- `cargo check --workspace`
- `cargo clippy --workspace --all-targets --message-format short -- -D warnings`
- `cargo test --workspace` — 383 passed, 0 failed, 1 ignored
- `cargo fmt -- --check`
- `git diff --check`

No instance was provisioned and no provider/storage mutation was made.

## Next

Re-run `--preflight` immediately before an approved paid campaign because capacity and price are live. After explicit approval of the exact $20 selected-plan envelope, run both L4 jobs, monitor object-store heartbeats/logs, guarantee teardown, ingest the reports, and choose the next optimization from measured bottlenecks.
