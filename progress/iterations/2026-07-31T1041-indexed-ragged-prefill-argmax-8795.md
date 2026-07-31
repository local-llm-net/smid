# indexed-ragged-prefill-argmax
kind: iteration   agent: dipankar   ts: 2026-07-31T10:41:17Z
files: [crates/smid-codegen-cuda/src/kernels.rs:683,crates/smid-runtime/src/engine.rs:3033,crates/smid-runtime/src/engine.rs:5506]

## Outcome

Corrected greedy ragged prefill so it reduces only one terminal vocabulary row
per request instead of running ArgMax over every prompt row.

## Implementation

- Added `smid_kernel_<id>_indexed`, a warp-first ArgMax companion accepting
  packed terminal-row indices.
- Registered the companion in both weighted production and generic CUDA
  compilation paths.
- Ragged prefill derives checked cumulative terminal rows and launches one
  block per request.
- CPU fallback uses the identical selected-row contract.
- Batched/chunked greedy APIs now receive exactly one token per request,
  eliminating both full-logit transfer and discarded prompt-row reductions.

## Validation

- Exact emitted source compiled with CUDA 12.6 for `sm_90` and `sm_89`.
- H100 indexed kernel: 14 registers, zero dynamic shared memory.
- L4 indexed kernel: 15 registers, 64 bytes static and zero dynamic shared
  memory.
- Full workspace tests passed (runtime 109/109).
- Strict workspace Clippy, formatting, and diff checks passed.
