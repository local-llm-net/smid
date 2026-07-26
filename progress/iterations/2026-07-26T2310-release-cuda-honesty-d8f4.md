# release-cuda-honesty
kind: iteration   agent: codex   ts: 2026-07-26T23:10:00Z
files: [crates/smid-runtime/src/engine.rs, crates/smid-runtime/src/server.rs, campaigns/l3-serve.yaml, campaigns/l4-bench.yaml, campaigns/l4-bench-diag.yaml, campaigns/l4-smoke-batch8.yaml, campaigns/l4-smoke-smollm2.yaml]

## Change

Added `SMID_REQUIRE_CUDA=1` to every GPU serve/benchmark campaign. When set,
CUDA engine initialization failure is fatal instead of falling back to the CPU
reference. A supplied `.smid` binary that cannot initialize its engine now
fails server startup; placeholder stub mode remains available only when the
caller explicitly supplies no binary.

Engine startup logs now state the selected execution target and kernel count.

## Why

L3/L4 health checks and performance reports must prove that the requested GPU
path is actually live. A CPU or placeholder fallback behind HTTP 200 can
produce valid-looking but meaningless GPU telemetry and spend budget without
testing the release candidate.

## Verify

- Runtime regression proves an invalid supplied binary fails before bind
  rather than starting in stub mode.
- Runtime and onstart suites pass.
- Workspace check, clippy `-D warnings`, fmt, and diff integrity pass.

## Next

Run the full workspace gate, push the checkpoint, then continue model-family
coverage and local parity diagnostics. A new L4 run remains gated on fresh
explicit spend approval.
