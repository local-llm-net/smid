# ADR 0007 — Content-addressed immutable artifacts

- Status: accepted

## Decision

Cacheable artifacts are keyed by BLAKE3 over canonical bytes and all semantic
inputs: source/model revision, target, compiler/schema version, analysis,
selection, policy, and compile settings. The same key is immutable locally and
in Hetzner Object Storage.

## Consequences

Re-publication is idempotent and artifacts are auditable across machines.
Determinism is tested. Telemetry and progress records are time-series evidence,
not content-addressed build outputs. Remote deletion is explicit and separate
from publication.
