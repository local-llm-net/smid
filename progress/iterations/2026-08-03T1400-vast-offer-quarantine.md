# vast-offer-quarantine
kind: iteration   agent: codex   ts: 2026-08-03T14:00:43Z
git_sha: 80104cd4bb50e33640111f7af47bea7bfa09601c
files: [crates/smid-cli/src/main.rs,crates/smid-cli/src/orchestrate_smoke.rs,crates/smid-cli/src/vastai_provider.rs,crates/smid-orchestrate/src/provider.rs]

## Change

- Ran the fusion-aware confidence binary on the preflight-selected H100 and L4 offers.
- Added repeatable `--exclude-offer-id` control to `smid orchestrate`.
- Preflight and live provisioning now share one deterministic cheapest-unexcluded selector.
- Provisioned instances retain their provider offer identity, and missing-startup-beacon failures include it in the durable failure reason.

## Why

- H100 run `3884edf5-e57b-40e7-9f4f-7838fc6502cd` and L4 run `66669562-3ae7-40fe-bced-e8bde06d20c6` never reached the first raw-curl pre-apt beacon. There was no Smid capture, onstart log, or software result.
- Both instances were terminated at the five-minute startup guard. Spend was $0.2631 on H100 and $0.0286 on L4, $0.2917 total.
- The live provider used the same deterministic selector as preflight, whose selected offers were H100 `43189292` and L4 `45699395`. Retrying without exclusion would risk paying the same unhealthy hosts again.
- Explicit quarantine makes the next preflight show the replacement hosts and prices before spend, while the existing per-job and per-session guards remain authoritative.

## Verify

- `cargo test --workspace --no-fail-fast`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- CLI help exposes the repeatable exclusion flag, and the selector regression proves an excluded cheapest offer advances to the next cheapest compatible host.

## Next

- Push the compute-control improvement and publish a portable binary pinned to it.
- Preflight H100 plus L4 with offers `43189292` and `45699395` excluded, then launch only if replacement hosts remain inside the campaign cap.
- Use the resulting CUDA evidence to validate the L2 semantic-boundary fix and continue into the major-family performance matrix.
