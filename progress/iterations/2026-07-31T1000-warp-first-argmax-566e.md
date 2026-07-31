# warp-first-argmax
kind: iteration   agent: dipankar   ts: 2026-07-31T10:00:17Z
files: [crates/smid-codegen-cuda/src/kernels.rs:683,crates/smid-runtime/src/engine.rs:2968,crates/smid-component-tests/src/l1.rs:1003]

## Outcome

Reduced the greedy decode ArgMax synchronization cost while preserving exact
CPU semantics across H100 and L4 code generation.

## Implementation

- Replaced the 256-thread shared-memory reduction tree and its eight
  block-wide barriers with warp shuffles and one cross-warp barrier.
- Removed the 2 KiB dynamic shared-memory launch allocation; the fixed
  256-thread launch stores only eight warp winners.
- Preserved the first-index tie rule and the established token-zero fallback
  for rows containing only NaN and/or negative infinity.
- Added a reusable source-dump diagnostic for compiling the exact emitted
  ArgMax kernel outside a paid GPU run.
- Expanded paid L1 coverage from 38 to 39 cases with a 4x513 adversarial
  matrix spanning cross-warp ties, cross-stride ties, NaNs, and infinities.

## Validation

- Exact generated CUDA compiled with CUDA 12.6 for `sm_90` and `sm_89`.
- `sm_90`: 15 registers, zero dynamic shared memory.
- `sm_89`: 13 registers, 64 bytes static shared memory, zero dynamic shared
  memory.
- Full workspace tests passed.
- Strict workspace Clippy passed.
- Formatting and diff checks passed.
