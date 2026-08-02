# Phase 1 — Exact Specialization (months 4–6, `v0.2`) — **IN PROGRESS**

> **Status (2026-08-02):** IN PROGRESS (began 2026-05-10). Runtime + benchmark harness are wired end-to-end; **the GPU path is validated live through L3** (L0 smoke, L1 per-kernel, L2 fingerprint, L3 serve+probe all pass on real vast.ai silicon). The `VastAiProvider`, Backblaze B2 storage, acceptance-gated telemetry, confidence-to-runtime policy compiler, and autonomous L0–L4 loop are live. **There is still no acceptance-qualified L4 headline result** — historical infrastructure-only successes now fail closed in economics — see "What's blocking" below.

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

## What's actually done vs. what's scaffold

### Lane A — Frontend & IR

- ✅ RoPE attention wired into IR builder (Q@K^T now includes rotary position embeddings).
- 🟡 Mistral 7B sliding window is carried into IR and enforced by CPU execution
  and emitted CUDA; local semantic/codegen tests pass, with checkpoint-level
  silicon validation still pending. Qwen 2.5 RoPE settings and Q/K/V projection
  biases are executable in IR, CPU, emitted CUDA, and binary packaging; full
  checkpoint/silicon validation remains.
- ✅ Weight-structure analysis pipeline: low-rank / sparse / codebook / outlier per tile, content-addressed by weight hash.
- ✅ Per-tile metadata format (rkyv archive).
- ✅ Analysis bundle versioning (schema v1; migration path exercised).

### Lane B — Algorithms & Analysis

- ✅ Parameterized cost models (`op_cost()`) by shape, dtype, and HBM bandwidth — not hardcoded `1.0`.
- ✅ cuBLASLt algorithm-selection wrapper.
- ✅ Exact weight-specialization: constant-folded matmul kernels per layer.
- ✅ Tile-shape autotuner registered.
- ✅ Offline sparse + low-rank decomposition recorded.

### Lane C — Codegen & Backends

- ✅ Megakernel fusion pass: full transformer block as one kernel with weights baked in.
- ✅ Tensor-core paths for fp16/bf16.
- ✅ Contract/einsum CUDA kernel implemented (was stub empty function body).
- ⚠️ H100 SXM 80 GB primary; H200 SXM 141 GB fast-follow on the same backend (selection-stage retuning only — no new codegen).

### Lane D — Runtime, Infra & Tooling

#### Inference runtime
- ✅ Continuous batching (vLLM-style: per-step batch composition).
- ✅ `Engine::forward()` routes multi-node modules through `run_module`; single-node MatMul keeps the fast path.
- ✅ Multi-node graph execution on CPU reference path is end-to-end (autoregressive test in `engine.rs::multi_layer_autoregressive_inference`).
- ✅ GPU kernel launch wired: `exec_matmul` and `exec_constant_folded_matmul` call into compiled `smid_kernel_N` functions via `cudarc` when a CUDA device is present — verification on real H100 pending vast.ai access.
- ✅ Engine grows an observer hook (`run_module_with_observer`) so the L2 verifier can hash every intermediate without duplicating the topo walk.

#### Benchmark harness
- ✅ MMLU eval suite with built-in questions, scoring, and accuracy reporting (CLI `eval --via-server` drives it through a live HTTP server).
- ✅ Benchmark harness v1 drives a live Smid HTTP server through `run_with_smid(.., smid_port)`; synthetic dose-response rows now render as `smid-estimate` so they aren't confused with measurements.
- ✅ MMLU evaluated against running baseline + Smid containers via HTTP (`run_mmlu_over_http`), feeding real numbers into `RunResult.mmlu_score`.
- ✅ Speedup computed from baseline / smid throughput pair via `compute_speedup` rather than a constant.
- ✅ CLI `bench` self-orchestrates: spawns the Smid server, waits for `/health`, runs the comparison, tears down.

#### Autonomous dev loop (new in 2026-05)
- ✅ `smid-storage` — Hetzner Object Storage client. Content-addressed artifacts, dedup index, telemetry, heartbeats, failure capture, reproducer schema. `InMemoryObjectStore` powers all orchestrator unit tests.
- ✅ `smid-orchestrate` — campaign YAML parser, `TestLayer` (L0–L4) + component-tag taxonomy, per-model immutable artifact mapping for multi-family batches, cost-ceiling state machine ($1/job + $20/session defaults), idle-timeout watchdog, heartbeat refresher (30 s), orphan detector, `/persistent` vs `/scratch` volume layout with protected-path checks, volume-inventory recorder.
- ✅ `smid-component-tests` — L0 smoke (compile + one forward), L1 per-kernel verifier (random inputs vs CPU reference, emits `KernelDiffReport` + `Reproducer` on mismatch), L2 per-node fingerprint (`first_divergence` pinpoints the broken layer boundary).
- ✅ CLI surface: `smid orchestrate --campaign foo.yaml [--layer Lx] [--only-tag ...]`, `smid storage list/heartbeats/volume-layout/volume-inventory`, `smid telemetry summary/triage/economics/confidence`, `smid replay --reproducer foo.json`.
- ✅ Triage report ranks component tags by failure-rate × volume × spend; markdown rendered + optional upload to `reports/{date}/triage.md`.
- ✅ `smid_orchestrate::Provider` — `VastAiProvider` implemented and live: cheap-spot search, try/destroy-on-error provision, double-DELETE teardown for failed-boot contracts, never touches `/persistent`. The orchestrator still refuses to provision without a provider, so ceilings can't be bypassed by accident.
- ✅ Reproducibility protocol — TTFT/throughput are now p50 across `protocol.measured_runs` (no longer single-shot).
- ✅ `$/qualified-success` dashboard — `smid telemetry economics` aggregates persisted records by GPU/model/workload/campaign, retains failed and unfinished spend, excludes dedup hits from the paid denominator, and reports `NO EVIDENCE` instead of a zero-cost pass. L4 success only qualifies when an explicit acceptance policy was evaluated. Bounded concurrent object reads keep the 87-record production rollup near seven seconds.

### What's blocking the exit criteria

The infrastructure blockers are cleared (provider live, GPU validated through L3, p50 metrics landed). What remains is the **L4 headline benchmark itself**:

1. **An acceptance-qualified L4 measurement.** L4 runs on **pivot A** — vast.ai disables Docker-in-Docker, so vLLM + SGLang install into isolated venvs and run as background processes (`smid bench` launches each via a `Process` `LaunchSpec`); TRT-LLM is deferred (not pip-installable). A real Qwen2.5-7B H100 run reached the harness but measured 0 MMLU and 0.09× baseline speed, exposing deterministic prefill-token and RoPE-position bugs that are now fixed. Acceptance gates, a pre-baseline Smid quality floor, structured-result requirements, and fail-closed economics landed afterward. As of 2026-08-02, stored H100 telemetry contains 22 paid attempts and $24.9346 spend, but its two historical `Success` records are explicitly classified as ungated and therefore provide **no release evidence**. The next silicon campaign must validate the corrected binary and produce a fresh gated result.
2. **TRT-LLM baseline (deferred).** The exit-bar's "≥1.5× TRT-LLM" claim can't be made under pivot A — only vs vLLM + SGLang. A later pass adds TRT-LLM via a separate instance per baseline or a multi-service image.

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
- CPU codegen — Phase 3 (Cranelift dependency is wired but unused in Phase 0–1).

## See also

- [phase-0-foundation.md](phase-0-foundation.md) — what we built on.
- [phase-2-approximation.md](phase-2-approximation.md) — what comes next.
- [../05-algorithm-library.md](../05-algorithm-library.md).
- [../07-compilation.md](../07-compilation.md).
