# ADR 0009 — `cudarc` over `cust` for the GPU runtime path

- Status: Accepted
- Date: planning phase

## Context

We need Rust bindings for the CUDA driver API to load cubins, manage device memory, dispatch kernels, and call cuBLAS / cuBLASLt / NVRTC. Two real options:

- [`cust`](https://github.com/Rust-GPU/Rust-CUDA) — part of the Rust-GPU project.
- [`cudarc`](https://github.com/coreylowman/cudarc) — by Corey Lowman; powers `dfdx` and `candle`'s CUDA backend.

## Decision

**`cudarc`** for the runtime / loader path. NVRTC reserved for autotuning experiments only; AOT path uses offline `nvcc`.

## Consequences

### Positive

- **Active maintenance.** `cudarc` has steady release cadence, used in production by candle (HuggingFace).
- **Pure FFI, dynamic load.** `cudarc` doesn't require CUDA at compile time; it dlopens `libcuda.so` / `libcudart.so` at runtime. This means a Smid binary can be built without a CUDA toolkit on the build box; only the runtime box needs the driver. That simplifies cross-compilation.
- **Wide coverage.** CUDA driver API + cuBLAS + cuBLASLt + cuDNN + cuRAND + NVRTC all in one crate. cuBLASLt is critical for our exact-baseline path.
- **Minimal abstraction overhead.** The API is thin over the C API; we can drop to FFI when we need to.

### Negative

- **No `ptx-builder` equivalent.** Rust-CUDA's `cust` ships `ptx-builder` for compiling Rust crates to PTX via NVPTX. We don't need this — Smid's kernels are `.cu` source compiled with `nvcc`, not Rust-source-via-NVPTX. So this isn't a real loss for our use case.
- **Smaller community than CUDA C++.** Bug surface is smaller than Rust-CUDA's because the project is younger; mitigation is well-tested patterns from candle.
- **API churn risk.** cudarc has had API changes across major versions; we pin a specific minor.

## Why not `cust`?

- Rust-CUDA was on a long hiatus through 2022–2023; renewed activity in 2024–2025 but the cadence is slower.
- `cust` wraps the CUDA Driver API specifically (not the Runtime API). Cleaner for AOT use cases — you load cubins and PTX directly. *We do this anyway.*
- `cust`'s `ptx-builder` is the canonical wrapper for Rust → PTX compilation. We don't go that route (we use offline `nvcc` on `.cu`).
- For runtime-load-and-dispatch, `cudarc` is the more modern, more actively maintained choice.

## Why offline `nvcc`, not NVRTC?

NVRTC compiles CUDA C source to PTX at runtime. Useful for:

- Kernel templates parameterized at deploy time.
- On-device autotuning that emits new kernel variants.

For Smid (an AOT compiler emitting target-specialized binaries), **NVRTC is the wrong default**: we want everything compiled offline so the deployed `.smid` binary is a static artifact + cubin. Reserving NVRTC for autotuning experiments only.

## Why CUTLASS + offline `nvcc` for kernels?

CUTLASS is header-only C++ templates. Pattern:

1. AOT generate a thin `.cu` shim per `(M, N, K, dtype)` configuration of interest.
2. Compile with `nvcc` in the compiler step.
3. Link the resulting cubin into `.smid`.

For dynamic shapes, generate a small dispatcher `.cu` that picks among CUTLASS instantiations.

This is exactly how vLLM and SGLang's custom kernels integrate. Mature pattern, well-supported tooling.

## Specific cudarc features we use

```toml
cudarc = { version = "0.13", features = [
    "cuda-12060",        // CUDA 12.6 minimum
    "cublas",            // dense matmul fallback
    "cublaslt",          // dense matmul with algorithm selection
    "nvrtc",             // autotuning experiments
] }
```

We do **not** enable `cudnn` for v1 — FlashAttention-v3 is the attention path of record, not cuDNN attention. We may enable `cudnn` later for specific ops.

## Alternatives considered

### `cust` (Rust-GPU)

Discussed above. Slower release cadence; ptx-builder we don't need.

### Hand-rolled bindgen against the CUDA C API

More work, no benefit. cudarc already does this; reinventing is wasteful.

### `gemm-rs` for matmul

GPU GEMM only via cuBLAS; no advantage over going direct.

## Future revisit criteria

We re-evaluate if cudarc maintenance slows or the project changes hands; we'd consider hand-rolling or moving to cust.

## See also

- [../07-compilation.md](../07-compilation.md).
- [../08-runtime.md](../08-runtime.md).
- [../targets/gpu-nvidia.md](../targets/gpu-nvidia.md).
