# exact-prefill-k32-confidence
kind: iteration   agent: codex   ts: 2026-07-31T11:28:27Z
files: [crates/smid-codegen-cuda/src/kernels.rs,crates/smid-runtime/src/engine.rs,crates/smid-component-tests/src/l1.rs,crates/smid-cli/src/main.rs,campaigns/megakernel-confidence.yaml]

## Change

- Added an exact BF16-weight prefill K=32 companion beside the established K=16 SIMT kernel.
- Added runtime selection via SMID_BF16_GEMM_K_TILE=32 without changing the default path.
- Added alternating H100/L4 confidence telemetry across attention-style (257x2048x1024) and MLP-style (129x4096x1024) projection shapes, requiring bit-exact paired outputs.
- Made greedy-prefill boundary telemetry alternate arm order, include warmups and medians, and pin weight-only precision.

## Why

Multi-row exact prefill was the dominant production MatMul fallback still locked to one hard-coded tile. The wider K tile halves block barriers while retaining ascending-K FMA order; paired per-SKU telemetry can now promote or reject it from measured evidence.

## Verify

- Full workspace tests and all targets passed.
- Strict workspace Clippy with all features passed.
- Formatting and diff checks passed.
- CUDA 12.6 production source compiled for sm_89 and sm_90.
- sm_89 K=32: 40 registers, 6208 B shared, zero spills (same registers as K=16).
- sm_90 K=32: 32 registers, 6208 B shared, zero spills (same registers as K=16).
- No paid GPU was provisioned; spend was $0.

## Next

- Build and pin the telemetry-enabled portable artifact, run no-spend campaign preflight, then collect the queued paired H100/L4 K=16/K=32 measurements before changing the production default.
