# ADR 0009 — cudarc for the NVIDIA runtime

- Status: accepted

## Decision

The launch runtime uses `cudarc` for CUDA driver/runtime access, NVRTC, cuBLAS,
and related bindings. Generated CUDA remains explicit Smid code so physical
dispatch and kernel evidence can be inspected.

## Consequences

CUDA/toolkit compatibility is part of target identity. Unsafe boundaries stay
small and tested. Changing bindings requires evidence that it solves a real
runtime or profiling limitation rather than preference.
