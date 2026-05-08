# Phase 2 — Approximation (months 7–9, `v0.3`)

The "headline capability" phase. Calibration-driven sensitivity analysis feeds a constrained optimizer that picks per-tile approximation strategies. **3× over TensorRT-LLM at <1% quality drop.**

## Goal

Smid produces inference binaries that are 3× the throughput of vendor stacks at the user's quality target. Per-tile algorithmic substitution is the load-bearing capability.

## Exit criteria

- Llama-3-8B + Llama-3-70B + Mistral 7B + Qwen 2.5 (carried over from Phase 1) **plus Phi 3 + Gemma 2 + DeepSeek (dense path) newly added** produce binaries that hit ≥ 3× TRT-LLM, ≥ 3.5× vLLM, ≥ 3× SGLang at MMLU drop ≤ 1.0%.
- Quality regression detector live: any binary whose runtime fingerprint diverges from the compile-time fingerprint by > threshold raises an alert.
- Calibration-set distribution UX: defaults shipped + production-traffic sampling tool first cut.
- Selection optimiser handles graphs of ≥ 10⁵ ops in < 60 s.

## Per-lane deliverables

### Lane A

- Calibration runner: takes a calibration set, runs forward passes, captures activations + outputs.
- Sensitivity-analysis framework: gradient method first; Hessian and empirical methods as opt-in.
- Per-tile error-budget format (rkyv archive); part of the analysis bundle.
- Quality-fingerprint format (calibration set + expected output hashes embedded in the `.smid` binary).
- **Phi 3 + Gemma 2 + DeepSeek (dense path) architecture support** in ingestion. DeepSeek MoE layers are out of scope; v1 ingestion errors out clearly on MoE checkpoints.

### Lane B

- **Approximate algorithm library**:
  - Maddness-style LUT matmul (CPU and GPU paths).
  - Performer / Linformer linear attention.
  - Polynomial softmax (degrees 3, 5, 7, calibrated per use site).
  - Approximate top-k via Misra-Gries sketch.
  - LSH-based top-p.
  - Approximate inverse sqrt (Quake-style + Newton).
- **Selection optimiser**: greedy with backtracking. Walks ops in topological order, picks cheapest passing local budget; if global validation fails, tightens worst contributors and re-selects.
- Algorithm error-model honesty tests in CI (random-perturbation harnesses).

### Lane C

- LUT kernel codegen for the gather + add pattern.
- Predicated sparse + low-rank fused into the megakernel.
- H200 selection-stage retuning for higher BW (different cost-model parameters mean different per-tile choices).

### Lane D

- Quality-regression detector (the runtime side of fingerprint validation).
- Per-binary fingerprint validation endpoint (`POST /smid/validate-fingerprint`).
- Calibration-set distribution UX: `smid calibration list` / `smid calibration build`.
- Production-traffic sampling tool first cut (with PII filter).
- Benchmark harness v2: quality-aware comparisons (Smid at <1% MMLU drop vs. baselines at exact); dose–response curves (quality vs. speedup at varying error budgets).
- The "claim 3× faster" report format finalised.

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
