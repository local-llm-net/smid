# ADR 0015 — Attribution before optimization

- Status: accepted
- Date: 2026-08-26

## Decision

No new end-to-end performance hypothesis is implemented until at least 90% of
the launch workload's Smid time is assigned to named regions. Each candidate
records wall share, limiter, proposed mechanism, optimistic bound, correctness
gate, and paired outcome.

## Consequences

Kernel work with no material end-to-end bound is deferred. Negative results
remain in the progress journal. The team may improve profiling infrastructure
before kernels because trustworthy attribution now sits on the critical path.
