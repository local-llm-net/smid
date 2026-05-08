# 10 — LoRA Strategy

LoRA fundamentally violates Smid's "weights are constants" assumption. Three approaches, all supported in v1, with different tradeoffs.

## 10.1 Pinned-base mode

Designate a set of "LoRA-touchable" layers (typically all attention QKVO and FFN projections) and compile them with a constraint that prohibits algorithm choices that disturb additive low-rank deltas. No Maddness-style LUT replacement, no sparse+lowrank decomposition that conflicts with LoRA structure, no aggressive value-quantization on those layers.

Remaining layers (embeddings, layer norms, sometimes MLP up/down depending on config) get full Smid optimization.

LoRAs load and apply at runtime. **Speedup vs. baseline: 1.5–2×** (less than full Smid because the bulk of compute is in pinned layers).

**When to use:** multi-tenant deployments where many small LoRAs are swapped at runtime.

## 10.2 Per-LoRA recompile

For tenant-pinned deployments where LoRAs change rarely, recompile the entire Smid binary per LoRA. Compile time: hours. Swap latency: minutes (binary load). **Speedup matches full Smid.**

The right answer for production deployments serving a fixed customer with their own fine-tune. Works because the LoRA-merged checkpoint hashes differently → different analysis bundle → different selection → different binary. The CAS layer catches any tensor that's identical between the base and the merged version (typically norms, embeddings).

**When to use:** dedicated tenant deployments with stable LoRAs.

## 10.3 LoRA-aware specialization (research, Phase 4)

**Sensitivity test required.** The hypothesis: LoRA deltas are themselves low-rank and structured, and can be subjected to the same approximation framework as base weights. The merged matrix `W + UVᵀ` has analyzable structure that may differ from `W`'s.

If `W` has been replaced by approximate algorithm `A_W` with error `e_W`, and we want to preserve quality after adding `UVᵀ`, we need combined error `e_W + e_LoRA ≤ tolerance`. Testable. If it holds for typical LoRAs in a target deployment, we pre-compile a "LoRA-aware" Smid binary that tolerates a class of LoRA perturbations.

Requires:

1. Sensitivity benchmark across realistic LoRAs (instruction-tuned, domain-tuned, style-tuned).
2. Empirical bounds on combined error.
3. Calibration-set extension that includes LoRA-perturbed forward passes.

**Decision for v1:** build pinned-base mode (definite), build per-LoRA recompile (definite), gate LoRA-aware specialization on the sensitivity benchmark results (research milestone after v0.5).

## Phase 4 plan

- Lane B owns the LoRA-aware sensitivity benchmark (1–2 quarter research effort).
- Lane C is gated on the milestone passing — if it doesn't, Lane C ships pinned-base + per-LoRA-recompile only, and we treat LoRA-aware spec as a v1.x research follow-up.
- Lane A owns the LoRA loader interface (compatible with HuggingFace's `peft` LoRA format).
- Lane D owns the runtime hot-swap path (pinned-base mode only — per-LoRA recompile mode just loads a new binary).

## What we're not doing in v1

- **LoRA fine-tuning.** Smid is inference-only; users bring their own LoRAs.
- **LoRA-of-LoRAs / chained LoRAs.** A future research direction; not v1.
- **LoRA on top of MoE-routed layers.** MoE itself is post-GA.
- **Q-LoRA / DoRA / other LoRA variants.** Pinned-base mode is generic over additive low-rank; specific variants need per-variant work.

## Risks

- **Pinned-base limits the wins.** A model where the bulk of compute is in attention/FFN projections (most modern LLMs) gives only 1.5–2× speedup in pinned-base mode. Customers comparing Smid vs. full-binary baselines need to know they're seeing constrained mode, not Smid's headline result.
- **Per-LoRA recompile creates a versioning problem.** Each LoRA version is a distinct binary; deployment pipelines have to track binary-LoRA pairs. Documentation surfaces this clearly.
- **LoRA-aware specialization may not be tractable.** If the sensitivity benchmark reveals that LoRA perturbations break too many algorithm choices, we're stuck with pinned-base or per-LoRA-recompile. Both are still valuable, but the third option is the differentiator. We commit to publishing the sensitivity-benchmark results regardless of outcome.

## Surface area

```
$ smid lora apply \
    --binary    ./build/llama-3-8b-h100.smid \
    --lora      ./loras/customer-A.lora \
    --mode      pinned-base \
    --out       ./build/llama-3-8b-h100-customer-A.runtime
```

For pinned-base, this is fast (seconds — just loads the LoRA into the runtime side-car). For per-LoRA recompile, this triggers a full pipeline run (analysis → selection → compile) and takes hours.

## See also

- [04-analysis.md](04-analysis.md) — how the analysis bundle handles LoRA-perturbed checkpoints.
- [05-algorithm-library.md](05-algorithm-library.md) — which algorithms are LoRA-friendly (the `applicability` constraint).
- [13-benchmarks.md](13-benchmarks.md) — comparing Smid+LoRA against vLLM's LoRA-multi-adapter and SGLang's similar mode.
