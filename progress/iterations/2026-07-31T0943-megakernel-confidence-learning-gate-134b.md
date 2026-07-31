# megakernel-confidence-learning-gate
kind: iteration   agent: dipankar   ts: 2026-07-31T09:43:35Z
files: [crates/smid-cli/src/main.rs:334,docs/development/vastai-workflow.md:1]

## Outcome

Closed the storage-to-policy side of the megakernel experiment loop.

## Implementation

- Added `smid telemetry confidence`.
- Reads `runs/*/confidence.json`, filters by campaign, and selects recent results by embedded capture time.
- Recomputes per-pair speedups from raw timings instead of trusting a headline scalar.
- Uses median paired speedup and relative median absolute deviation to resist outliers.
- Fails closed on schema drift, incomplete L1/L2 suites, A/B numerical error, sample-count mismatch, or incorrect launch deltas.
- Emits `enable`, `keep-two-launch`, `collect-more`, or `reject` per GPU SKU.
- Supports repeated `--require-sku` plus `--enforce` for an automated cross-SKU release gate.

## Policy

- Default speedup threshold: `1.03x`.
- At least five paired samples.
- Relative MAD must be at most 10%.
- Both the baseline two-launch contract and experimental one-launch contract must match exactly.
- Missing required SKU evidence keeps the default off.

## Validation

- Four focused assessment tests cover stable speedup, neutral performance, noisy/short evidence, numerical failure, and launch-contract failure.
- Strict workspace Clippy passed.
- Full workspace tests passed.
- CLI help and workflow documentation cover the production command.
