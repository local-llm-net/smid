# vast-volume-cache-lane
kind: iteration   agent: codex   ts: 2026-07-25T14:39:55Z
git_sha: dad0f43
files: [crates/vastai-client/src/client.rs,crates/smid-cli/src/vastai_provider.rs,crates/smid-cli/src/main.rs,crates/smid-orchestrate/src/campaign.rs,docs/development/object-storage.md]

## Change

- Wired existing Vast volumes through campaign parsing, offer selection, instance creation, and run metadata.
- Restricted volume-backed compute to the volume physical machine, attached it at `/workspace`, and never create or delete a volume.
- Added content-addressed model caching, versioned vLLM environments, readiness markers, and atomic partial-file promotion on persistent storage.
- Corrected market semantics: on-demand creation omits a bid price and unavailable offers fail fast instead of leaving stopped contracts.
- Documented storage locality, billing, credential exposure, and the object-store fallback.

## Why

The prior `volume_id` plumbing was inert, so expensive artifacts were repeatedly downloaded to ephemeral disks. A volume is host-local on Vast; ignoring that affinity makes attachment invalid. Partial downloads and half-installed environments could also poison future runs, while sending a price for on-demand blurred compute-market intent.

## Verify

- `cargo fmt -- --check`
- `cargo check --workspace`
- `cargo clippy --workspace --all-targets --message-format short -- -D warnings`
- `cargo test --workspace` — 377 passed, 0 failed, 1 ignored
- `cargo run -q -p smid-cli -- orchestrate --campaign campaigns/l4-bench.yaml --dry-run` — two jobs planned, no API call or spend
- `git diff --check`

No Vast API or paid-compute call was made because credentials are not configured.

## Next

After credentials are configured locally, perform read-only Vast volume/instance inventory and object-store checks. Determine whether an existing volume host has a suitable H100/A100 offer; otherwise retain the object-store plus ephemeral-compute lane. Present the exact first paid campaign, SKU, ceiling, and estimated cost for explicit approval before provisioning.
