# Phase 2 — Approximation (months 7–9, `v0.3`)

> **Status:** PREMATURELY SEEDED (~25% complete). Algorithms are registered in the catalog but 3 of 6 have `can_apply: false` — no empirical validation has been run. Sensitivity analysis returns an empty map. Calibration runner produces synthetic outputs. Benchmark harness v2 is still synthetic formulas. **This phase is effectively blocked on Phase 1 runtime completion** — you cannot validate approximate algorithms without real forward passes.

The "headline capability" phase. Calibration-driven sensitivity analysis feeds a constrained optimizer that picks per-tile approximation strategies. **3× over TensorRT-LLM at <1% quality drop.**

## Goal

Smid produces inference binaries that are 3× the throughput of vendor stacks at the user's quality target. Per-tile algorithmic substitution is the load-bearing capability.

## Exit criteria

- Llama-3-8B + Llama-3-70B + Mistral 7B + Qwen 2.5 **plus Phi 3 + Gemma 2 + DeepSeek (dense path) newly added** produce binaries that hit ≥ 3× TRT-LLM, ≥ 3.5× vLLM, ≥ 3× SGLang at MMLU drop ≤ 1.0%. Phi-3 fused QKV/gate-up layouts and LongRoPE semantics are implemented; real-checkpoint/silicon validation remains before this exit bar is met.
- Quality regression detector live: any binary whose runtime fingerprint diverges from the compile-time fingerprint by > threshold raises an alert.
- Calibration-set distribution UX: defaults shipped + production-traffic sampling tool first cut.
- Selection optimiser handles graphs of ≥ 10⁵ ops in < 60 s.

## What's actually done vs. what's scaffold

### Lane A

- ⚠️ **Calibration runner** — `run_calibration()` produces synthetic placeholder outputs. Not running real forward passes.
- ⚠️ **Sensitivity-analysis framework** — `analyze()` returns an empty SensitivityMap. Gradient-based perturbation not implemented; blocked on runtime.
- ✅ Per-tile error-budget format (rkyv archive).
- ⚠️ Quality-fingerprint format scaffold only.
- 🟡 **Qwen 3 dense + Phi 3 + Gemma 2/3 text ingestion** — executable local/emitted-CUDA lowerings are implemented (Qwen 3 per-head Q/K RMSNorm; Phi fused layouts and LongRoPE; Gemma 2 attention/scaling/softcaps/four norms; Gemma 3 Q/K Norm, six-layer attention policy, dual RoPE bases, and linear scaling). Real checkpoint/silicon validation remains. Gemma 3 multimodal, Qwen 3 MoE, and DeepSeek MLA/MoE remain unsupported.

### Lane B

- ✅ **Algorithm catalog registered** with 6 approximate algorithms: Maddness LUT, Performer/Linformer, LSH attention, polynomial softmax, PQ matmul, approximate top-k, approximate inverse sqrt.
- ⚠️ **3 of 6 have `can_apply: false`** — Maddness (no published GPU kernel), Performer (causal LM accuracy degradation), Polynomial softmax (no GPU validation). All need empirical validation blocked on Phase 1 runtime.
- ⚠️ **PQ matmul** correctly restricted to `m <= 4` (decode-only) in applicability.
- ✅ **Selection optimizer** — greedy budget-aware filtering works. Falls back to exact when no approximate algorithm fits the per-tile budget. No backtracking implemented yet.
- ⚠️ Honesty tests registered but unvalidated algorithms are flagged.

### Lane C

- ⚠️ **LUT kernel codegen** — scaffold for gather+add pattern only.
- ⚠️ **Predicated sparse + low-rank** — scaffold, not fused into megakernel.
- ✅ H200 selection-stage retuning (different cost-model parameters).

### Lane D

- ⚠️ **Quality-regression detector** — scaffold with basic divergence check; no real fingerprint validation pipeline.
- ⚠️ **Per-binary fingerprint validation** — endpoint scaffold only.
- ⚠️ **Benchmark harness v2** — still synthetic formulas. No dose-response curves from real measurements.
- ⚠️ Calibration-set distribution UX — not started.
- ⚠️ Production-traffic sampling tool — not started.

## Why this phase is blocked

```
Phase 1 runtime (real forward passes)
    → real calibration runner
        → real sensitivity analysis (perturb tiles, measure divergence)
            → empirical validation of approximate algorithms (honesty tests)
                → selection backtracking with real error data
                    → non-synthetic benchmark harness v2
```

Every deliverable in Phase 2 depends on having real inference output to measure against. Until Phase 1's runtime produces non-placeholder tokens from real safetensors checkpoints, Phase 2's work is structural scaffold without empirical grounding.

## Critical path

The Phase 2 internal dependency chain:

```
Lane A: calibration runner  →  sensitivity framework  →  error budgets
                                                              ↓
                                                       Lane B: selection
                                                              ↓
                                                Lane C: codegen for the chosen algorithms
                                                              ↓
                                       Lane D: quality regression + bench v2
```

This is a longer serial path than Phase 0/1. Mitigation: Lanes B/C/D parallelise on small models first (8B), reserve 70B for the final week.

## Risks

- **Calibration set quality is fragile.** A bad calibration produces good benchmarks and bad production. Mitigation: production-traffic sampling tool ships before any external customer touches Phase 2 output.
- **Compounding errors across approximations.** Per-tile budgets sometimes don't compose. Mitigation: global validation step is mandatory in selection's backtracking loop. Documented in [06-selection.md](../06-selection.md).
- **Quality evals are inadequate.** Standard benchmarks miss production-relevant failure modes. Mitigation: custom-eval tooling is the v0.3 deliverable; we eat our own dog food on internal calibrations.
- **Algorithm error models lie.** An algorithm whose declared error doesn't match its actual error invalidates the per-tile budget. Mitigation: random-perturbation honesty test in CI; non-passing algorithms aren't registered.
- **Compile time grows.** Sensitivity analysis on a 70B model is expensive. Mitigation: gradient-only by default; empirical only on top-k; analysis bundle is content-addressed and cached.

## Out of Phase 2 scope

- ILP solver — Phase 6+ (post-GA, customer-pull driven).
- Learned policy — Phase 6+ (research-grade).
- CPU target — Phase 3.
- LoRA — Phase 4.

## See also

- [../04-analysis.md](../04-analysis.md).
- [../06-selection.md](../06-selection.md).
- [../11-calibration.md](../11-calibration.md).
- [phase-1-exact-spec.md](phase-1-exact-spec.md).
- [phase-3-cpu-target.md](phase-3-cpu-target.md).
