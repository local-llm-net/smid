# confidence-policy-all-hypotheses
kind: iteration   agent: codex   ts: 2026-07-31T11:39:22Z
files: [crates/smid-cli/src/main.rs,docs/development/vastai-workflow.md,docs/development/gpu-learning-batches.md]

## Outcome

Extended the uploaded confidence reader from a megakernel-only report into a three-hypothesis per-SKU policy gate.

## Implementation

- Parses exact-prefill and greedy-prefill telemetry as backward-compatible optional sections.
- Validates L1/L2 gates, experiment schemas, paired sample counts, exact K=16/K=32 numerical identity, cross-experiment GPU identity, launch counters, and claimed device-to-host bytes.
- Reuses paired median and relative-MAD statistics across experiments.
- Requires every exact-prefill projection shape to clear the threshold; the slowest shape decides promotion and the noisiest shape decides whether more samples are needed.
- Emits one per-run table covering megakernel, K=32, and indexed-prefill policies.
- --enforce now requires all three candidates on every required SKU; legacy documents remain megakernel-assessable and surface collect-more for missing experiments.

## Verify

- smid-cli tests: 55/55 plus e2e and empirical sensitivity passed.
- Seven focused confidence-policy tests passed, including slow-shape rejection, transfer-contract rejection, numerical rejection, noise handling, and legacy compatibility.
- Strict workspace Clippy with all targets/features passed.
- Formatting and diff checks passed.

## Next

- Run the already-pinned H100/L4 batch when paid execution is intentionally started, then feed both uploaded documents directly into smid telemetry confidence --enforce. Until then, continue product-path auditing without changing unmeasured defaults.
