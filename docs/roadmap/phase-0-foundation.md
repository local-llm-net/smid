# Phase 0 — Foundation (months 1–3, `v0.1`)

The skeleton phase. End-of-phase: a Smid binary on H100 matches TensorRT-LLM ±10% on Llama-3-8B at exact quality. No approximation, no megakernel fusion, no CPU target, no LoRA. The point is to prove the **plumbing works**: ingestion → IR → analysis-stub → selection-stub → exact-codegen → packaging → runtime → benchmark.

## Goal

Demonstrate that the end-to-end pipeline runs and produces a working inference binary. Establish the contracts (IR shape, `Algorithm` trait, `Provider` trait) that the rest of the project depends on.

## Exit criteria

- A `.smid` binary built from a Llama-3-8B safetensors checkpoint serves OpenAI-API requests on an H100 SXM 80 GB instance.
- Throughput on a `chat-mixed` workload is within ±10% of TensorRT-LLM on the same hardware at matched quality (MMLU drop < 0.1% — exact compute, no approximation).
- The IR contract is published in [02-ir.md](../02-ir.md) and stable: changing it requires Lane A approval.
- The `Algorithm` trait is published in [05-algorithm-library.md](../05-algorithm-library.md) and stable.
- The benchmark harness can run Smid alongside vLLM, SGLang, TRT-LLM, llama.cpp and produce a comparison report.
- The dispatcher exists, talks to vast.ai via the generated client, runs CI on every PR, and the `$/successful-test` dashboard is live.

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

## Critical path

Lane A's IR contract lands by **week 4**. Lanes B / C / D mock against the contract until then; week 4 onwards everyone integrates against the real types.

```
Week 1 ─ 2:  Lane A drafts IR; Lanes B/C/D mock.
Week 3:      IR contract review; Lane A finalises.
Week 4:      IR contract frozen.
Week 5 ─ 8:  All lanes building against the real IR.
Week 9 ─ 11: Integration; first end-to-end run.
Week 12:     Phase 0 demo + retrospective.
```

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
