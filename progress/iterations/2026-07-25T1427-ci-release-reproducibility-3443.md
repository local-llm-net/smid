# ci-release-reproducibility
kind: iteration   agent: codex   ts: 2026-07-25T14:27:29Z
git_sha: ee7d35a
files: [.github/workflows/ci.yml:17,Dockerfile.build:1,crates/smid-dispatcher/src/hot_sku.rs:128]

## Change
Made the exact CI contract pass across the workspace without broad lint suppression; documented public APIs; modernized deprecated AWS/minijinja calls; corrected reference-loop implementations; and fixed hot-SKU scheduling so a not-yet-due high-priority item cannot starve ready work.

Pinned Rust and CI to 1.97.1, digest-pinned the Bullseye release image, and added locked BuildKit caches for Cargo registry, git, and release artifacts. Release export is copied outside the ephemeral target mount.
## Why
The repository had 66 unformatted Rust files and strict Clippy failed across multiple crates, so GitHub CI could not honestly serve as a merge gate even after its external billing block is cleared. Release builds also followed floating stable and rebuilt the full dependency graph after source-only changes.

Storage and compute policy remains content-addressed object storage for immutable artifacts, persistent caches only for expensive reusable data, isolated disposable run scratch, and paid instances guarded by spend ceilings, heartbeat/idle watchdogs, and teardown.
## Verify
`cargo fmt -- --check`; `cargo clippy --workspace --all-targets -- -D warnings`; `cargo check --workspace`; `cargo test --workspace`: 372 passed, 0 failed, 1 ignored.

Pinned Docker cold release: 3m35s. Unchanged warm compile: 0.34s. Both exports are byte-identical, 30 MiB, SHA-256 `00ed9bba87f87958e042c2015e57b2d3586e8c8ef163db9fafbe147d9c5c4388`, max required GLIBC_2.30, and `/smid --version` succeeds in clean Debian Bullseye.

GitHub Actions remains externally blocked before job start by account payment/spending-limit state; this is not a code failure.
## Next
After root `.env.local` is configured, validate Vast.ai and object storage read-only, enumerate any existing smid-labelled instances/heartbeats, and verify artifact dedup/inventory. Then propose the smallest hypothesis-driven L0/L1 GPU campaign with explicit SKU, bid, wall-clock, job/session ceilings, cache plan, and guaranteed teardown for operator approval before any paid provisioning.
