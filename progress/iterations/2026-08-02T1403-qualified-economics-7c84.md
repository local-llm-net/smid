# qualified-economics
kind: iteration   agent: codex   ts: 2026-08-02T14:03:29Z
files: [crates/smid-storage/src/telemetry.rs,crates/smid-cli/src/main.rs,crates/smid-orchestrate/src/orchestrator.rs,docs/roadmap/phase-1-exact-spec.md]

## Change

Added `smid telemetry economics`, a production campaign-economics rollup over
persisted object-store telemetry. It groups by GPU, model, workload, campaign,
or all records; supports exact filters and JSON output; retains failed and
unfinished spend; excludes dedup hits from the paid-attempt denominator; and
reports `NO EVIDENCE` rather than treating zero successes as a zero-cost pass.

Made L4 qualification explicit and backward-compatible. New telemetry records
persist whether a benchmark acceptance policy was evaluated. Legacy L4
`Success` records default to ungated and do not count as release evidence,
while successful L0-L3 component checks continue to qualify directly.

Added bounded 16-way `TelemetryStore::get_many` retrieval with deterministic
input ordering, and moved summary, triage, and economics to it. This replaces
up to 200 serial object-store round trips. Updated the Phase-1 roadmap to
remove the completed dashboard blocker and record the actual L4 evidence gap.

## Production evidence

The first serial real-B2 rollup stalled for minutes and was stopped read-only.
After bounded concurrency, the same 87-record rollup completed in 6.75 seconds.
After fail-closed legacy qualification, the final read-only rollup completed in
7.14 seconds and reported:

- H100 SXM 80 GB: 0 qualified / 22 attempts, 2 ungated legacy successes,
  20 failures, $24.9346 spend, `NO EVIDENCE`.
- A100 SXM 40 GB: 4 / 4 qualified, $0.0636 per qualified result, `FAIL` versus
  the Phase-1 $0.05 target.
- Any-CUDA spot: 27 / 54 qualified, 6 ungated L4 successes, $0.0306 per
  qualified result, `PASS`.

This corrects the historical July Qwen H100 harness completion that stored
`Success` before acceptance hardening despite measuring 0 MMLU and 0.09x.
No object-store data was mutated, no Vast instance was provisioned, and no GPU
spend was incurred.

## Verify

- `cargo check --workspace --all-targets`
- `cargo test --workspace --no-fail-fast`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Storage regressions cover bounded ordering, missing records, deterministic
  grouping, invalid costs, no-success evidence, and legacy ungated L4 success.
- Orchestrator regressions prove acceptance evaluation is persisted on both
  passing and failing gated runs.

## Next

Use the already-pinned H100+L4 confidence campaign to collect the first fresh
post-hardening silicon evidence. Then compile the result into runtime policy
and use the economics/model/workload views to size the next multi-family batch.
