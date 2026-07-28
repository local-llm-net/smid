# Roadmap

Smid's roadmap is a 2-D grid: **6 phases × 4 swimlanes**. The phase axis is what's shipping (v0.1 → v1.0+); the swimlane axis is who's working on what concurrently. The grid lets independent contributors advance without colliding on a single critical path.

## Swimlane charters (constant across phases)

| Lane | Charter |
|---|---|
| **A — Frontend & IR** | Ingestion (safetensors / GGUF / .pt), IR design, weight loading, calibration-set tooling, analysis-bundle on-disk format. Owns the IR contract that all other lanes depend on. |
| **B — Algorithms & Analysis** | `Algorithm` trait + implementations, weight-structure analysis, sensitivity analysis, selection optimizer. The "math" lane. Owns the `Algorithm` trait contract. |
| **C — Codegen & Backends** | Scheduling, fusion, lowering. GPU: cudarc + nvcc + CUTLASS templates. CPU: Cranelift → clang+intrinsics. Per-target tuning. The "performance" lane. |
| **D — Runtime, Infra & Tooling** | axum + tokio runtime, paged KV cache, observability, `progenitor`-codegen vast.ai client, R2 plumbing, dispatcher, CI, **benchmark harness**. The "ship-it" lane. |

Lanes A and B publish stable contracts (IR shape; `Algorithm` trait) by end of Phase 0, week 4. Everything else iterates underneath. Weekly trunk integration; PRs against a contract require API review on the contract-owning lane.

## Phase × Lane grid

| Phase | Months | Tag | Lane A | Lane B | Lane C | Lane D |
|---|---|---|---|---|---|---|
| ✅ 0. Foundation | 1–3 | `v0.1` | IR v0; Llama-3-8B ingestion; rkyv schema; sled cache schema | `Algorithm` trait + cost/error/applicability/codegen contract; exact-only stubs | GPU codegen scaffold (stub kernels); megakernel-of-one demo deferred | Runtime skeleton; benchmark harness v0; CI; e2e round-trip |
| 🔧 1. Exact specialization | 4–6 | `v0.2` | ✅ RoPE attention + sliding window in IR; ✅ Mistral/Qwen support; weight-structure analysis pipeline done | ✅ Parameterized cost models; ✅ cuBLASLt wrapper (telemetry-only — not wired to runtime, see progress-analysis.md §4); ✅ exact weight-spec; ✅ `Context::allow_unvalidated_approx` opt-in for the 3 gated Phase 2 algos | ✅ Megakernel fusion pass; ✅ runtime-JIT shared-activation BF16 warp-GEMV decode, exact-quality tiled SIMT prefill, and opt-in WMMA tensor-core paths; ⚠️ tile-shape autotuner registered but telemetry-only; ✅ H100 SXM validated through L3; H200 fast-follow | ✅ Continuous batching; ✅ MMLU eval suite (`eval --via-server` runs through live HTTP); ✅ scheduler autoregressive loop; ✅ multi-layer CPU inference; ✅ Engine::forward routes multi-node; ✅ **GPU kernel launch validated live on vast.ai through L3** (cudarc); ✅ harness drives live Smid server, real MMLU + p50 speedup; ✅ **autonomous dev loop**: `smid-storage` (Backblaze B2, Hetzner still supported), `smid-orchestrate` (campaign YAML + cost ceilings + heartbeats + live `VastAiProvider`), `smid-component-tests` (L0/L1/L2/L3 verifiers), `smid replay`, `smid telemetry triage`; ⚠️ **L4 headline benchmark** the only open exit-bar (0/11 live runs, in shake-out — see progress-analysis.md) |
| 🔧 2. Approximation | 7–9 | `v0.3` | ⚠️ Calibration runner scaffold only; ⚠️ sensitivity analysis returns empty map; ✅ per-tile error-budget format | ✅ Algorithm catalog registered (6 approx); ⚠️ 3 of 6 `can_apply: false` — no empirical validation; ✅ greedy budget-aware selector | ⚠️ LUT kernel codegen scaffold; ⚠️ predicated sparse + low-rank scaffold; ✅ H200 selection retuning | ⚠️ Quality-regression detector scaffold; ⚠️ per-binary fingerprint validation scaffold; ⚠️ benchmark harness v2 still synthetic |
| 🔧 3. CPU target (broad) | 10–12 | `v0.4` | ✅ CPU-aware bundle layout; ✅ per-target capability descriptors (AMX, AVX-512, SVE2, Apple) | ✅ CPU-favoured algorithms (LUT, INT8/VNNI, AMX attention, SVE2 FlashAttention); ✅ per-ISA kernel templates | ✅ Three CPU backends: AMX (Granite), AVX-512 (Turin/Genoa), SVE2 (Graviton 4/3); ✅ VNNI INT8 GEMM; ✅ Apple Accelerate (vDSP/cBLAS) | ✅ Benchmark harness v3 (`run_cpu()`); ✅ AWS spot + Latitude.sh dispatcher lanes; ✅ sled-backed job queue |
| 🔧 4. LoRA + Production | 13–15 | `v0.5` | ⚠️ LoRA loader not implemented; ⚠️ A100/L40S/B200 bundle layouts not started | ⚠️ LoRA-aware sensitivity not started; ⚠️ pinned-base algorithm constraints not started | ⚠️ A100/L40S/B200 backends not started — descriptor-only | ✅ MMLU eval suite; ✅ CLI eval + lora subcommands; ⚠️ production observability not started; ⚠️ tenant-deployment docs not started |
| 5. GA | 16–18 | `v1.0` | Customer-onboarding tooling; checkpoint-import diagnostics; multi-checkpoint deploy bundles | Algorithm coverage hardening; long-tail evals; FP4 per-tile selection on B200 productionised | **B200 GA**; multi-GPU TP codegen (NCCL on GPU, shared-memory on CPU); hybrid CPU+GPU; cross-target binary-pack format finalised | GA hardening; SLA observability; public docs; case studies |
| 6+. Post-GA | 19+ | `v1.1+` | MoE / SSM (Mamba) ingestion; long-context-specific paths; checkpoint-format fuzzing | Architecture-specific algorithm catalogs; LoRA-aware specialization if research passed | **MI300X** (CDNA3/HIP/Composable Kernels); **GB200 NVL72** rack-mode TP-via-NVLink-switch; Grace standalone via hybrid; Graviton 5; Snapdragon X; IBM Power | Hosted offering experiments; edge runtime experiments (Apple Silicon production path) |

Per-phase docs:

- [phase-0-foundation.md](phase-0-foundation.md)
- [phase-1-exact-spec.md](phase-1-exact-spec.md)
- [phase-2-approximation.md](phase-2-approximation.md)
- [phase-3-cpu-target.md](phase-3-cpu-target.md)
- [phase-4-lora-prod.md](phase-4-lora-prod.md)
- [phase-5-ga.md](phase-5-ga.md)
- [phase-6-post-ga.md](phase-6-post-ga.md)

## Mermaid Gantt

```mermaid
gantt
    dateFormat  YYYY-MM
    title       Smid roadmap (relative months from kickoff)
    excludes    weekends
    todayMarker off

    section Phase 0 — Foundation (v0.1)
    IR + ingestion + rkyv/sled schema       :a0,   2026-06, 3M
    Algorithm trait + exact baselines       :b0,   2026-06, 3M
    GPU codegen scaffold + megakernel demo  :c0,   2026-06, 3M
    Runtime + vast.ai client + bench v0     :d0,   2026-06, 3M

    section Phase 1 — Exact spec (v0.2)
    Weight-structure analysis               :a1, after a0, 3M
    Exact weight-spec + sparse/low-rank     :b1, after b0, 3M
    Megakernel fusion + H100/H200           :c1, after c0, 3M
    Continuous batch + bench v1             :d1, after d0, 3M

    section Phase 2 — Approximation (v0.3)
    Calibration runner + sensitivity        :a2, after a1, 3M
    Approximate library + selection         :b2, after b1, 3M
    LUT codegen + fused approx              :c2, after c1, 3M
    Quality fingerprint + bench v2          :d2, after d1, 3M

    section Phase 3 — CPU target (v0.4)
    CPU bundle layout + capability descs    :a3, after a2, 3M
    CPU-favoured algorithms                 :b3, after b2, 3M
    Three CPU backends in parallel          :c3, after c2, 3M
    CPU bench harness + AWS/Latitude lanes  :d3, after d2, 3M

    section Phase 4 — LoRA + Prod (v0.5)
    LoRA loader + per-LoRA recompile        :a4, after a3, 3M
    LoRA-aware sensitivity research         :b4, after b3, 3M
    A100/L40S/B200 codegen begins           :c4, after c3, 3M
    Production observability                :d4, after d3, 3M

    section Phase 5 — GA (v1.0)
    Onboarding + checkpoint diagnostics     :a5, after a4, 3M
    Algorithm coverage hardening            :b5, after b4, 3M
    B200 GA + multi-GPU + hybrid CPU+GPU    :c5, after c4, 3M
    GA hardening + public docs              :d5, after d4, 3M

    section Phase 6+ — Post-GA (v1.1+)
    MoE / SSM ingestion                     :a6, after a5, 6M
    Architecture-specific catalogs          :b6, after b5, 6M
    MI300X + GB200 NVL72 + Graviton 5       :c6, after c5, 6M
    Hosted offering experiments             :d6, after d5, 6M
```

The Mermaid diagram is illustrative — phase dates stay relative ("month 1, month 2, ...") in writing; the absolute kickoff date is set in stone the week we start work and the gantt is regenerated.

## Critical-path callouts (where parallel breaks down)

- Phase 0 Lane A's IR contract *must* land by week 4. Lanes B/C/D mock against the contract until then.
- Phase 2 Lane B's selection optimizer is hard-blocked by Phase 2 Lane A's calibration runner (intra-phase dependency).
- Phase 4 Lane B's LoRA-aware research milestone gates Phase 4 Lane C's LoRA-aware codegen path. Negative result → Lane C falls back to per-LoRA recompile only; documented as non-failing.
- Phase 5 B200 FP4 codegen depends on Phase 4 Lane C's B200 backend bring-up; if B200 inventory on vast.ai stays scarce mid-2026, we burn on-demand budget for Phase 4 Lane C ramp.

## Success criteria per phase

| Phase | Headline metric | Pass bar | Status |
|---|---|---|---|
| ✅ 0 | Pipeline compiles end-to-end | All tests pass; e2e round-trip works; stubs validate codegen path. | **MET** — scaffold delivered; workspace now at 357 tests (grew through Phase 1). |
| 🔧 1 | Smid binary on H100 vs TRT-LLM | 1.5–2× at exact quality | **PARTIAL (≈95%)** — GPU path **validated live through L3** (L0 smoke, L1 per-kernel, L2 fingerprint, L3 serve+probe all pass on vast.ai); `VastAiProvider` live; p50 bench metrics landed. The only open exit-bar is the **L4 headline benchmark** (Qwen2.5-7B vs vLLM+SGLang on H100; TRT-LLM deferred under pivot A), in live shake-out — 0/11 live runs, $13.63 spent, each a captured/root-caused failure (see [progress-analysis.md](../development/progress-analysis.md) + [failure-catalog.md](../development/failure-catalog.md)). |
| 🔧 2 | Smid vs TRT-LLM at <1% MMLU drop | 3× | **NOT MET** — algorithms registered but 3 of 6 have `can_apply: false`; no empirical validation. |
| 🔧 3 | Smid vs llama.cpp on Granite Rapids | 5× at matched quality | **PARTIAL** — all codegen paths done; real silicon burn-in pending. |
| 🔧 4 | Tenant deployment live | 1+ paying customer in production | **NOT STARTED** — LoRA loader, A100/L40S/B200 backends, production backends all scaffold; CLI eval + lora commands done. |
| 5 | GA | public release; docs; SLA | Not started. |
| 6+ | Architecture / SKU coverage | MoE, SSM, MI300X, GB200, Graviton 5 | Not started. |

**Version/phase offset note:** Version numbers start at v0.1 for Phase 0. Phase N corresponds to v0.(N+1). For example: Phase 0 = v0.1, Phase 1 = v0.2, Phase 5 = v1.0.

## See also

- [../00-vision.md](../00-vision.md) — what we're trying to do.
- [../05-algorithm-library.md](../05-algorithm-library.md) — the moat.
- [../targets/hardware-matrix.md](../targets/hardware-matrix.md) — what we ship for.
- [../risks.md](../risks.md) — what could go wrong with this plan.
