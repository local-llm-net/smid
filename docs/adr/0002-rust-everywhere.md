# ADR 0002 — Rust for the entire stack

- Status: Accepted
- Date: planning phase

## Context

Smid is a compiler + runtime + CI/dispatcher. Three plausible language splits:

1. **Rust everywhere** — frontend, IR, analysis, selection, codegen orchestration, runtime, dispatcher, vast.ai client.
2. **Rust runtime + Python compiler** — common in ML projects (vLLM, SGLang). Python's ecosystem (numpy, torch, scipy) helps with analysis and calibration code.
3. **Rust runtime + Rust frontend / analysis + C++ for MLIR integration** — what the original spec drafts considered.

## Decision

**Rust everywhere.** No Python in production code paths. No C++ except where strictly required (CUDA kernel sources via `.cu` → `nvcc`; clang for AVX-512/AMX hot paths). Calibration / analysis tooling is Rust; we use HuggingFace's Rust crates (`safetensors`, `tokenizers`, `hf-hub`) instead of the Python equivalents.

## Consequences

### Positive

- **Single deployable binary.** Smid compiler and runtime are static-ish Rust; cross-compile via `cargo-zigbuild` or build inside `nvidia/cuda:12.x-devel`.
- **No Python runtime in production.** Removes a large class of deployment surprises (GIL, library versioning, packaging, GLIBC mismatches).
- **Strong type system end-to-end.** The IR's enum-dispatch, the `Algorithm` trait, the rkyv archive schema all benefit from Rust's exhaustiveness checking.
- **One ecosystem to depend on.** crates.io is mature for the things we need (`tokio`, `axum`, `tracing`, `serde`, `safetensors`).
- **Concurrency is sound.** `Send` / `Sync` discipline plus `tokio` make the dispatcher straightforward; equivalent Python would be wrestling the GIL or escaping to Cython.

### Negative

- **Python ML ecosystem is missing for analysis / calibration code.** We have to implement the gradient / Hessian / empirical sensitivity passes ourselves rather than calling into `torch.autograd`. We accept this; the analysis is fundamentally a numerical pipeline that Rust handles fine via `ndarray` + `nalgebra` + custom blas-bridge.
- **CUDA kernel authoring is in CUDA C++.** `cudarc` doesn't change that — kernels are still `.cu` files compiled with `nvcc`. We accept this; the kernel content is small and well-isolated.
- **Smaller ML community.** We can't easily lift research-paper code (which is overwhelmingly Python). Mitigation: research-paper algorithms get re-implemented in Rust for the algorithm library; this is a feature not a bug because we can write them with proper error models.
- **Rust learning curve for ML researchers.** Hiring constraint. Mitigation: the `Algorithm` trait is well-scoped; new contributors implement one trait, not the whole stack.

### Neutral

- **Compile times.** Smid's Rust crate set is moderate; cold builds are minutes, incremental builds seconds. Acceptable.

## Alternatives considered

### Rust runtime + Python compiler — rejected

The compiler has hot paths (analysis is multi-hour for a 70B model; we want to optimise it). Python adds GIL contention and packaging fragility. The compiler has a significant numerical surface (gradient passes, codebook fitting, low-rank decomposition); doing this in Rust gives us better performance and tighter error handling.

### Rust runtime + Rust frontend / analysis + C++ for MLIR — rejected with the MLIR decision

ADR 0001 rejects MLIR for v1; without MLIR there's no need for C++ in the compiler middle. We retain C++ only for kernel sources (CUDA `.cu` files) and the occasional clang-driven hot kernel (`.c` with intrinsics). Both are well-isolated.

## Specific Rust crate choices

See [../development/local-development.md](../development/local-development.md) for the full dep list. Key picks:

- **rkyv 0.8.x** — IR/bundle/binary serialisation; see [adr/0003-rkyv-for-serialisation.md](0003-rkyv-for-serialisation.md).
- **sled 0.34** — cache index behind `BlobStore` trait; see [adr/0004-sled-with-blobstore-trait.md](0004-sled-with-blobstore-trait.md).
- **cudarc** — GPU runtime + cuBLAS / cuBLASLt / NVRTC bindings; see [adr/0009-cudarc-over-cust.md](0009-cudarc-over-cust.md).
- **Cranelift** — CPU codegen v0; see [adr/0010-cranelift-then-llvm-cpu.md](0010-cranelift-then-llvm-cpu.md).
- **axum + tokio + tracing** — runtime server; standard choice.
- **safetensors + tokenizers + hf-hub** — HuggingFace's Rust crates for ML data formats.

## See also

- [../development/local-development.md](../development/local-development.md).
- [adr/0001-mlir-vs-custom-ir.md](0001-mlir-vs-custom-ir.md).
