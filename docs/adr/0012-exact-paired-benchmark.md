# ADR 0012 — Exact same-host paired benchmark

- Status: accepted
- Date: 2026-08-26 (supersedes the broader benchmark-harness wording)

## Decision

The launch claim is determined by a same-host paired Qwen2.5-7B/L4
`throughput-batch-8` comparison against pinned tuned vLLM. Smid must reach
1.7x throughput with matched exact quality in three stable pairs. All inputs,
versions, identities, cost, and raw evidence are retained.

Microbenchmarks and component suites diagnose or qualify a physical path but
cannot satisfy the product gate.

## Consequences

Protocol changes invalidate comparison with prior ratios. Baseline tuning must
remain credible. Failed and excluded rows remain visible with reasons. An
unmet gate is reported as failure rather than reframed around a winning metric.
