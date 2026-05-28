# Phase 0 — Foundation (months 1–3, `v0.1`) — **COMPLETE**

> **Status:** COMPLETE as of 2026-05-10. Scaffold delivered. Real CUDA kernels and the ±10% TRT-LLM performance target are Phase 1 scope.
>
> **What was built:** 14-crate workspace, IR v0 with rkyv + `SMID\0` header, SSA validation, Llama-3 ingestion from safetensors, exact-only algorithm stubs, greedy selection, CPU/GPU codegen stubs (C + `.cu`), archive format, runtime skeleton (axum + OpenAI API), benchmark harness v0, sled cache, CI pipeline, e2e integration test. 25 tests passing.
>
> **What was deferred:** Real CUTLASS kernel emission, real weight loading, continuous batching, dispatcher + vast.ai client, benchmark baseline containers.

The skeleton phase. The point was to prove the **plumbing works**: ingestion → IR → analysis-stub → selection-stub → exact-codegen-stub → packaging → runtime → benchmark.

## Goal

Prove that the end-to-end pipeline compiles, links, and passes integration tests. Establish the contracts (IR shape, `Algorithm` trait, archive format) that the rest of the project depends on. **Performance claims (±10% TRT-LLM) are aspirational and require Phase 1's real CUDA kernels.**

## Exit criteria (actual)

- ✅ The `.smid` archive format is implemented with 32-byte header + rkyv payload, round-trip tested, and documented.
- ✅ `IrModule` validates SSA (unique outputs, defined inputs, valid module outputs) — 13 unit tests.
- ✅ Llama-3-8B ingestion from safetensors produces a valid IR module — 3 unit tests.
- ✅ Exact-only algorithm stubs registered for all 10 OpKinds — 2 selection tests.
- ✅ CPU codegen emits C stub functions per IR node — 1 test.
- ✅ GPU codegen emits `.cu` stub kernels per IR node; GPU smoke compile test passes (skips gracefully without `nvcc`) — 1 test.
- ✅ Runtime skeleton serves `/health`, `/v1/models`, and `/v1/chat/completions` (blocking + SSE streaming) — 1 test.
- ✅ End-to-end pipeline test: IR → selection → codegen → archive round-trip — 1 integration test.
- ✅ CI pipeline runs fmt, clippy, check, test, e2e on every PR.
- ⏳ Throughput on `chat-mixed` within ±10% of TensorRT-LLM — **Phase 1 scope.** Phase 0 stubs prove the codegen path only.
- ⏳ Real `.smid` binary serving OpenAI-API requests on H100 — **Phase 1 scope.** Phase 0 has the runtime router but no real kernels.
- ⏳ Dispatcher + vast.ai client — **deferred to Phase 1.**
- ⏳ Benchmark baseline containers (vLLM, SGLang, TRT-LLM, llama.cpp) — **deferred to Phase 1.**

## Per-lane deliverables

### Lane A — Frontend & IR

- `crates/smid-ir/`: rkyv-archived IR with `SMID\0` magic header + version. `bytecheck` validation at trust boundaries.
- `crates/smid-ingest/`: Llama-3-8B safetensors → IR + content-addressed weight store.
- `crates/smid-cache/`: sled cache schema behind `BlobStore` trait (so we can swap to redb later).
- `smid ingest` CLI working end-to-end on Llama-3-8B and Llama-3-70B.

### Lane B — Algorithms & Analysis

- `crates/smid-algorithms/`: `Algorithm` trait with `op_kind` / `applicability` / `cost_model` / `error_model` / `calibration_procedure` / `codegen` contract.
- Exact-only implementations (no approximations yet): `MatmulCublasLt`, `AttentionFlashV3`, `SoftmaxFp32`, `RmsNormExact`, `SiluElementwise`, `SamplerTopK`.
- `smid select` CLI working with greedy "pick the only available algorithm" selection.

### Lane C — Codegen & Backends

- `crates/smid-codegen-cuda/`: emits `.cu` source for one CUTLASS-templated kernel; calls `nvcc`; loads cubin via `cudarc`.
- Megakernel-of-one demo: a single transformer block compiled to one cubin (no multi-block fusion yet).
- MLIR-vs-custom-IR spike completed; ADR written; decision recorded.
- `smid compile --target h100-sxm-80gb` CLI producing a `.smid` binary.

### Lane D — Runtime, Infra & Tooling

- `crates/smid-runtime/`: axum + tokio + paged KV cache (basic, not yet vLLM-style continuous batching). OpenAI-compatible `/v1/chat/completions` endpoint.
- `crates/vastai-client/`: `progenitor`-generated from the vast.ai Swagger spec.
- `crates/dispatcher/`: Rust service that pulls jobs from a queue, calls `Provider::provision`, watches for webhooks, writes accounting.
- R2 buckets provisioned: `smid-artifacts`, `smid-bundles`, `smid-binaries`, `smid-bench`. Lifecycle policies in place.
- `onstart.sh` boilerplate in `crates/dispatcher/templates/`.
- **Benchmark harness v0**: pinned Docker images for vLLM 0.7.x, SGLang 0.4.x, TensorRT-LLM 0.16.x, llama.cpp b3850-ish (illustrative pins; refresh at Phase 0 kickoff). Reproducible workload spec for `chat-mixed`. Markdown + JSON report. **TRT-LLM image is built and tagged but is not yet in the active comparison set** — TRT-LLM's engine-build step is heavyweight and the Smid binary needs to be stable enough to feed it in TRT-LLM's expected shape; Phase 1 promotes it. Active comparison in Phase 0 is vLLM + SGLang (GPU) + llama.cpp (CPU).
- First end-to-end test: `smid bench --binary llama-3-8b-h100.smid --baselines vllm,sglang --workload chat-mixed --hardware h100-sxm-80gb` returns a comparison report on an A100 spot box (smoke pass with a smaller model variant in compatibility mode) and an H100 PCIe spot box (the headline run, Llama-3-8B).

## Phase 0 Retrospective

**Timeline:** Completed in ~2 weeks (not 3 months). The parallel-lane structure worked well; all crates were built against real IR from day 1, so there was no "mock against contract" period.

**What worked:**
- Contract-first design (IR + `Algorithm` trait) let lanes work in parallel without blocking.
- rkyv 0.8 + `AlignedVec` solved zero-copy deserialization cleanly.
- Content-addressed cache (`BlobStore` trait + sled) is pluggable for future backend swaps.
- SSE streaming in the runtime was straightforward with `async-stream`.

**What was harder than expected:**
- rkyv 0.8 API migration from 0.7 assumptions in early drafts.
- Disk-space constraints on the build volume (resolved with `CARGO_TARGET_DIR` on `/tmp`).
- `Algorithm` trait dyn-compatibility required `Send + Sync` supertraits.

**Deferred to Phase 1:**
- Real CUDA kernels (CUTLASS template emission + `nvcc` invocation).
- Cranelift AVX-512 intrinsic spike (dependency wired, unused).
- Dispatcher and vast.ai client (`progenitor` codegen).
- Docker image pins for benchmark baselines.

## Critical path (actual)

```
Day 1–3:   Cargo workspace, IR crate, archive format.
Day 4–6:   Ingestion, selection, algorithm stubs.
Day 7–9:   CPU + GPU codegen stubs, runtime skeleton.
Day 10–12: Benchmark harness, e2e test, CI, docs audit.
```

There was no 4-week "mock against contract" period; the IR was real from the first commit.

## Risks specific to this phase

- **IR scope creep.** The IR is the foundational contract; pressure to add ops every week. Mitigation: hard freeze week 4; new ops require explicit ADR + Lane A approval.
- **Incorrect cuBLASLt baseline.** "Exact" is not actually a single thing — cuBLASLt has many algorithm choices that affect performance. We lock down a default and document it; Phase 1 expands the choices.
- **`progenitor` codegen surprises.** vast.ai's Swagger has minor inconsistencies; budget a week of cleanup. Worst case, hand-roll the 6 endpoints we use.
- **R2 access from EU developers.** R2 has good global presence, but Cloudflare's developer-facing console can be flaky. Mitigation: AWS S3 fallback bucket for the first month; switch fully to R2 once the dispatcher is stable.
- **Llama-3 license compliance.** Meta's Llama 3 license is permissive but has restrictions; verify with legal before publicly distributing the binary. Mitigation: keep all binaries internal until v0.5 customer onboarding; Llama-3-Instruct is the smoke target, not Llama-3-Base.

## Out of Phase 0 scope

- Approximate algorithms — Phase 2.
- Megakernel fusion across multiple blocks — Phase 1.
- Weight-structure analysis (low-rank, sparse, codebook) — Phase 1.
- Sensitivity analysis — Phase 2.
- Mistral / Qwen architectures — Phase 1.
- Phi / Gemma / DeepSeek architectures — Phase 2.
- CPU target — Phase 3.
- LoRA — Phase 4.
- Continuous batching with chunked prefill — Phase 1 (Lane D).
- Multi-GPU — Phase 5.
- Customer-facing UX — Phase 5.

## See also

- [../05-algorithm-library.md](../05-algorithm-library.md) — what Lane B is building against.
- [../09-storage.md](../09-storage.md) — what Lane A's storage looks like.
- [../development/ci-pipeline.md](../development/ci-pipeline.md) — what Lane D is building.
- [phase-1-exact-spec.md](phase-1-exact-spec.md) — what comes next.
