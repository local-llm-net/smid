# Phase 1 — Exact Specialization (months 4–6, `v0.2`)

The "free wins" phase. We have not yet introduced approximation; the goal is to capture what knowing the weights and the hardware buys us when we still must produce exact-equivalent output.

## Goal

Smid binaries on H100/H200 demonstrate **1.5–2× throughput over TensorRT-LLM at exact quality** on the `chat-mixed` and `long-context-decode` workloads, by:

- Constant-folding weight-specialized kernels.
- Tile-shape autotuning per matmul shape.
- Megakernel fusion of transformer blocks.
- Tensor-core paths for fp16/bf16.
- H200's larger HBM bandwidth retunes selection (no new backend code).

## Exit criteria

- Llama-3-8B + Llama-3-70B both compile to working binaries on H100 SXM and H200 SXM.
- **Mistral 7B + Qwen 2.5 architectures land** (similar Llama-family decoder shape; small lift).
- Throughput on `chat-mixed` ≥ 1.5× TRT-LLM, ≥ 1.7× vLLM, ≥ 1.5× SGLang at exact quality (MMLU drop < 0.1%).
- Throughput on `long-context-decode` ≥ 2× the same baselines (where megakernel fusion buys the most).
- Benchmark harness v1 reports against TRT-LLM + vLLM + SGLang on H100/H200 with reproducibility protocol.
- `$/successful-test` for the GPU lane stable below $0.05/test on A100 spot.

## Per-lane deliverables

### Lane A

- Weight-structure analysis pipeline: low-rank / sparse / codebook / outlier per tile, content-addressed by weight hash.
- Per-tile metadata format (rkyv archive).
- Analysis bundle versioning (the schema is now > v1; we exercise the migration path).
- **Mistral 7B + Qwen 2.5 architecture support** in ingestion (`--arch mistral` / `--arch qwen`). Sliding-window attention metadata and Qwen RoPE settings carried into IR for per-head algorithm selection.

### Lane B

- Exact weight-specialization: constant-folded matmul kernels per layer.
- Tile-shape autotuner: select the cuBLASLt tile shape per `(M, N, K, dtype)` configuration.
- Offline sparse + low-rank decomposition (record the decomposition; Phase 2 will use it for approximation, but Phase 1 only uses it as another exact-equivalent representation).
- cuBLASLt algorithm-selection wrapper.

### Lane C

- Megakernel fusion pass: full transformer block as one kernel with weights baked in.
- Tensor-core paths for fp16/bf16 (mandatory for large tiles).
- Tile-shape autotuner driver.
- H100 SXM 80 GB primary; H200 SXM 141 GB fast-follow on the same backend (selection-stage retuning only — no new codegen).

### Lane D

- Continuous batching (vLLM-style: per-step batch composition).
- Benchmark harness v1: TRT-LLM + vLLM + SGLang on H100/H200; pinned upstream tags; long-context decode + prefill workloads added.
- Reproducibility protocol documented in [13-benchmarks.md](../13-benchmarks.md).
- Analysis-bundle CDN on R2 (large bundles sit on R2; the dispatcher pulls when needed).
- `$/successful-test` dashboard live.

## Critical path

Phase 1 has fewer hard inter-lane dependencies than Phase 0 — the IR and trait contracts are stable now. The notable internal dependencies:

- Lane B's tile-shape autotuner needs Lane C's codegen to actually produce variants; budget overlap weeks 5–6.
- Lane D's benchmark harness can't add TRT-LLM until Lane C's binary is stable enough to run TRT-LLM-style workloads.

## Risks

- **TensorRT-LLM is fast.** TRT-LLM has a real engineering team. Closing 1.5–2× over them at *exact quality* is a real bar. If we miss, Phase 1 doesn't ship the headline number; we fix in Phase 2 with approximation. Plan: don't oversell Phase 1's bar externally.
- **H200 fast-follow assumes nothing breaks.** It's the same compute die; if it does break (driver-level surprise), the H200 work expands. Mitigation: ship H100 first, H200 last week of phase.
- **Megakernel register pressure.** A whole transformer block as one kernel can blow the per-SM register budget. Mitigation: scheduler rejects the fusion plan if it does; falls back to multi-kernel; this is documented as expected.

## Out of Phase 1 scope

- Approximation — Phase 2.
- Sensitivity analysis — Phase 2.
- Phi / Gemma / DeepSeek architectures — Phase 2.
- CPU — Phase 3.

## See also

- [phase-0-foundation.md](phase-0-foundation.md) — what we built on.
- [phase-2-approximation.md](phase-2-approximation.md) — what comes next.
- [../05-algorithm-library.md](../05-algorithm-library.md).
- [../07-compilation.md](../07-compilation.md).
