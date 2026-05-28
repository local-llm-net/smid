# Phase 4 — LoRA + Production (months 13–15, `v0.5`) — **NOT STARTED**

> **Status:** NOT STARTED (prematurely seeded at ~10% completeness). The roadmap originally declared this "IN PROGRESS" but the actual code is nearly all scaffolding or `todo!()`. Eval suites (MMLU, HellaSwag, GSM8K) were recently implemented but LoRA loading, A100/L40S/B200 backends, and production observability have not been started. **This phase is blocked on Phase 1 runtime completion** — production backends need real inference to validate against.
>
> **What actually exists:**
> - Lane A: Target-bundle layout descriptors (structs) for A100, L40S, B200 exist but no actual per-target weight repacking or capability descriptors are implemented.
> - Lane B: LoRA-aware sensitivity benchmark not started. Pinned-base algorithm constraints not started.
> - Lane C: A100/L40S/B200 backends are descriptor-only — no target-specific kernels or selection retuning.
> - Lane D: MMLU eval suite is implemented (17 tests passing). CLI `lora` and `eval` subcommands are `todo!()`. No production observability (structured logging, Prometheus metrics, OTel tracing). No tenant-deployment docs.

The "tenant deployments live" phase. LoRA support shipped in two of three modes (pinned-base + per-LoRA recompile); the third (LoRA-aware specialization) is gated on a research milestone. Production observability is real. A100 + L40S backends opened. B200 codegen begins.

## Goal

A paying tenant runs Smid in production with their own LoRA. Production observability exposes the metrics that operators care about. B200 codegen is functional but not yet GA.

## Exit criteria

- Pinned-base LoRA mode works for hot-swap LoRA serving on H100/H200.
- Per-LoRA recompile mode works for tenant-pinned deployments (compile time hours; load time minutes).
- LoRA-aware sensitivity research milestone: pass / fail decision recorded; if pass, Lane C ships LoRA-aware codegen; if fail, scope cleanly drops to two modes.
- A100 (no FP8) + L40S (GDDR6) backends compile working binaries.
- B200 (Blackwell, FP4 selection per-tile) compiles a working binary on-demand; not yet production-grade.
- Production observability: per-request metrics + traces + logs; SLA-compliant alerting.
- Tenant-deployment docs published.
- At least one customer in production.

## Per-lane deliverables

### Lane A

- LoRA loader (compatible with HuggingFace `peft` LoRA format).
- Per-LoRA recompile entrypoint (`smid lora compile`).
- Pinned-base mode metadata in the IR + bundle.
- A100 + L40S + B200 **target-bundle layouts** (per-target weight repacking + capability descriptors, feeding Lane C's new backends). Ingestion itself is target-independent; the work here is the bundle-layout side that pairs with Lane C's codegen.

### Lane B

- **LoRA-aware sensitivity benchmark** (research milestone — gates Lane C):
  - Sensitivity test across realistic LoRAs (instruction-tuned, domain-tuned, style-tuned).
  - Empirical bounds on combined error.
  - Calibration-set extension that includes LoRA-perturbed forward passes.
- Pinned-base algorithm constraints (no Maddness LUT replacement on QKVO/MLP-projection layers; conservative quantization on touched layers).
- Long-tail evals.

### Lane C

- A100 backend (no FP8; selection retuned to use INT8 + algorithmic compression for what FP8 would have given).
- L40S backend (no NVLink; GDDR6 bandwidth model — selection more aggressively chooses bandwidth-saving algorithms).
- **B200 codegen begins**: Blackwell tensor-core MMA shapes, FP4 selection per-tile, NVLink 5 topology in the cost model. Not yet production-grade.
- LoRA-aware codegen path **if Lane B research passes**; per-LoRA-recompile fast path otherwise.

### Lane D

- Production observability: structured logs (JSON via `tracing`), per-route metrics (Prometheus), distributed tracing (OTel over OTLP).
- Tenant-deployment docs (one-page how-tos for the common deployment shapes).
- Bid + reliability tuning on vast.ai (we have enough data to optimise).
- LoRA-related extensions to the benchmark harness (vLLM multi-LoRA mode, SGLang's similar mode).

## Critical path

The LoRA-aware research milestone is the binary gate:

```
Lane B research milestone (months 13–14)
   ├── PASS → Lane C ships LoRA-aware codegen path (months 14–15)
   └── FAIL → Lane C scope drops to per-LoRA recompile only; freed time goes to A100/L40S/B200 backend depth
```

Either branch ships v0.5 cleanly; the difference is the third LoRA mode being available in v0.5 vs. deferred to v1.x.

## Risks

- **LoRA-aware specialization may not be tractable.** That's why it's a research milestone, not a commitment. Two-LoRA-mode v0.5 still ships; the third option is the differentiator if it works.
- **B200 inventory on vast.ai is scarce mid-2026.** Mitigation: budget extra on-demand spend for B200 development; consider Crusoe / RunPod fallback.
- **Tenant deployment surfaces customer-specific failure modes.** Mitigation: at least 4 weeks of co-development with the first customer; their PRs become our regression tests.
- **A100 / L40S "no FP8" path is genuinely different.** Selection has to lean harder on algorithmic compression. Mitigation: this is a *feature* of the demo story (pure algorithmic wins on hardware that has no FP8 cheat); we want it to look strong.

## Out of Phase 4 scope

- B200 production-ready (GA) — Phase 5.
- Multi-GPU tensor-parallel codegen — Phase 5.
- Hybrid CPU+GPU — Phase 5.
- ILP solver in selection — Phase 6+ (post-GA, customer-pull driven).
- AMD MI300X — Phase 6+.

## See also

- [../10-lora.md](../10-lora.md).
- [phase-3-cpu-target.md](phase-3-cpu-target.md).
- [phase-5-ga.md](phase-5-ga.md).
