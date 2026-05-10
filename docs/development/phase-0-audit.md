# Phase 0 Exit Criteria Audit

Date: 2026-05-10

## Summary

All Phase 0 **scaffold** deliverables are implemented and tested. The end-to-end pipeline (ingest → IR → selection → codegen → archive) compiles, links, and passes integration tests.

The aspirational performance target (Smid binary within ±10% of TensorRT-LLM on Llama-3-8B) requires a compiled `.smid` binary with real CUDA kernels, which is Phase 1 scope. Phase 0's purpose was to prove the plumbing works, and that is achieved.

## Exit Criteria Checklist

### Core Contracts (DONE)

| Criteria | Status | Evidence |
|---|---|---|
| IR contract published and stable | **DONE** | `crates/smid-ir/` — rkyv serialization, `SMID\0` magic header, schema versioning, SSA validation, 13 unit tests |
| `Algorithm` trait published and stable | **DONE** | `crates/smid-algorithms/src/algorithm.rs` — `op_kind`, `applicability`, `cost_model`, `error_model` methods; `Catalog` registry |
| Exact-only stubs for every OpKind | **DONE** | `crates/smid-algorithms/src/stubs.rs` — 10 exact stubs (MatMul, Contract, Softmax, Norm, Elementwise, Gather, Reduce, KvRead, KvWrite, Sample) |

### Pipeline Stages (DONE)

| Stage | Status | Evidence |
|---|---|---|
| Ingestion | **DONE** | `crates/smid-ingest/` — safetensors format detection, metadata reading, Llama-3 config inference, IR builder with 3 tests |
| Selection | **DONE** | `crates/smid-selection/` — greedy exact-only selector with cost minimization, 2 unit tests |
| CPU Codegen | **DONE** | `crates/smid-codegen-cpu/` — emits C stub functions per IR node, 1 unit test |
| GPU Codegen | **DONE** | `crates/smid-codegen-cuda/` — emits `.cu` stub kernels per IR node, 1 unit test |
| Archive Format | **DONE** | `crates/smid-ir/src/archive.rs` — 32-byte header + rkyv payload, `IrArchive` for aligned access, 6 unit tests |
| Runtime Server | **DONE** | `crates/smid-runtime/` — axum router, `/v1/models`, `/v1/chat/completions` (blocking + streaming), `/health`, 1 unit test |
| Blob Store | **DONE** | `crates/smid-cache/` — `BlobStore` trait + `SledBlobStore` with CAS, 3 unit tests |
| Benchmark Harness | **DONE** | `crates/smid-bench/` — workload specs with content hashing, report generation (Markdown + JSON) |

### Integration (DONE)

| Test | Status | Evidence |
|---|---|---|
| End-to-end pipeline | **DONE** | `crates/smid-cli/tests/e2e.rs` — builds Llama IR, selects algorithms, emits CPU+GPU code, archives round-trip |
| CI pipeline | **DONE** | `.github/workflows/ci.yml` — fmt, clippy, check, test, e2e on every PR |

### Not Yet Achieved (Phase 1+)

| Criteria | Why | Resolution Path |
|---|---|---|
| Working `.smid` binary on H100 | Needs real CUDA kernel compilation and execution (CUTLASS kernels, not stubs) | Phase 1 — `smid-codegen-cuda` CUTLASS template emission + `nvcc` invocation |
| Throughput within ±10% of TRT-LLM | Needs real model weights, compiled kernels, and GPU execution | Phase 1 — exact-only end-to-end inference |
| Dispatcher + vast.ai client | Requires `progenitor` codegen against vast.ai Swagger | Phase 0 week 10–12 per roadmap |
| Real benchmark runs against vLLM/SGLang | Needs working binary + baseline containers | Phase 1 |
| Weight-structure analysis | Needs tensor SVD, sensitivity profiling | Phase 1 |
| Sensitivity analysis | Needs calibration set and per-op error measurement | Phase 2 |

## Test Summary

```
smid-ir       : 13 tests  — SSA validation, archive round-trip, header checks
smid-ingest   :  3 tests  — config inference, IR construction, matmul counting
smid-cache    :  3 tests  — sled roundtrip, CAS success, CAS fail
smid-selection:  2 tests  — exact stub selection, empty catalog failure
smid-codegen-cpu   : 1 test — C file emission
smid-codegen-cuda  : 1 test — .cu file emission
smid-runtime  : 1 test — server health check
smid-cli (e2e): 1 test — full pipeline smoke test
----------------------------------------------
TOTAL         : 25 tests, all passing
```

## Recommendations

1. **Phase 1 critical path:** The next bottleneck is real CUDA kernel emission in `smid-codegen-cuda`. The stub approach proves the pipeline; CUTLASS template integration is the real work.
2. **CPU codegen:** The Cranelift dependency is wired but unused. Consider a spike in week 1 of Phase 1 to validate Cranelift's ability to emit AVX-512 intrinsics for the exact matmul stub.
3. **Benchmark harness:** The workload hash and report format are solid. The next step is Docker image pins for baselines (vLLM 0.7.x, SGLang 0.4.x, llama.cpp b3850).
