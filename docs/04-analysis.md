# 04 — Analysis

Analysis is the offline stage that produces the **analysis bundle** — the artifact that drives every selection decision downstream. It runs once per `(checkpoint, target, calibration_set)` triple and is content-addressed, so re-running with identical inputs is a cache hit.

Two halves run independently:

1. **Weight-structure analysis** — per-tensor, target-independent. What's *in* this weight matrix?
2. **Sensitivity analysis** — per-op, calibration-set-driven. How much does perturbing each tile move output quality?

Their outputs combine into the per-tile error budget that selection consumes.

## Weight-structure analysis

For each weight tensor and each tile within it, decompose into discoverable structure:

- **Block-level zero / near-zero regions.** Tiles dominated by values within ε of zero — these are "free" sparsity that quantization-aware training would have found.
- **Effective rank** via SVD. Most attention projection matrices have effective rank below their nominal dim (often 30–60% for QKV, less for output projections). We record the singular-value spectrum, not just the rank.
- **Value clustering.** For each candidate ε, what's the smallest codebook (k-means centroids over sub-vectors) that approximates the tile within ε? Output: `(k, ε)` pareto curve per tile.
- **Sparse + low-rank decomposition.** `W ≈ S + UVᵀ` with bounded sparsity. We record `(rank, density)` pairs along the pareto curve.
- **Outlier identification.** Heavy-tailed values (typically per-channel in attention) that quantization clobbers. Recorded as a sparse outlier matrix `O` plus a per-channel scale.
- **Per-tile rank / conditioning / value distribution.** Summary statistics for each tile.

This is target-independent because it operates on the weights, not the hardware. A 70B model takes multi-hour CPU time. It's embarrassingly parallel (one tile = one task). We checkpoint every N tiles so a crash doesn't lose work.

## Sensitivity analysis

Sensitivity tells us *how much each tile's accuracy actually matters*. Three methods, in increasing order of cost:

| Method | What it does | Cost | Accuracy |
|---|---|---|---|
| **Gradient** | Backward pass on a quality loss; gradient magnitude per tile is the sensitivity score. | Cheap (1 forward + 1 backward over calibration set). | Approximate. Misses second-order effects. Good enough for first-pass ranking. |
| **Hessian** | Diagonal Hessian approximation per tile via Hutchinson's trick or K-FAC. | Expensive (10–100× gradient). | Captures second-order effects; better predictor of true sensitivity. |
| **Empirical** | Inject perturbations per tile, measure output divergence directly. | Most expensive (one forward pass per tile, per perturbation). | Most accurate. Ground truth. |

**v1 default**: gradient-based, with empirical refinement on the top-k highest-sensitivity tiles for confidence. Hessian is opt-in (`--analysis hessian`) and used for high-stakes deployments.

The output is a per-tile **sensitivity score** in [0, ∞). High score → tight error budget; low score → loose budget.

## Per-tile error budget

The bridge from sensitivity scores to error budgets:

1. The user specifies a global quality target (e.g., `--target-quality "MMLU drop ≤ 0.5%"`).
2. We allocate the global budget across tiles inversely proportional to sensitivity, normalized by the algorithm library's worst-case error model.
3. The per-tile budget is what selection optimizes against.

Concrete example: for a 70B Llama, sensitivity scores span ~5 orders of magnitude across tiles. A tile with sensitivity 100× the median gets ~100× tighter error budget — typically forcing it to exact computation. A tile at 0.01× median gets a budget loose enough that Maddness-style LUT matmul satisfies it.

## Calibration sets

The sensitivity analysis is only as good as the calibration set. **A bad calibration set produces a Smid binary that looks fine on benchmarks and fails on production traffic.** This is the single biggest deployment risk.

We supply curated defaults (a balanced mix from MMLU, HellaSwag, GSM8K, HumanEval, MT-Bench), but the documentation and tooling should aggressively push users toward **domain-specific calibration**. See [11-calibration.md](11-calibration.md) for construction guidance and the production-traffic sampling tool.

The calibration set is part of the analysis-bundle hash key. Two analyses with different calibration sets are *different bundles* and don't share cache entries.

## Bundle format

The analysis bundle is an rkyv archive at `analysis-bundles/<blake3(checkpoint || target || calibration)>.bundle`. Contents:

```text
AnalysisBundle {
    schema_version:  u32,
    checkpoint_hash: [u8; 32],
    target_id:       TargetId,           // e.g. "h100-sxm-80gb"
    calibration_id:  [u8; 32],           // hash of the calibration set
    weight_analyses: Map<WeightHash, WeightAnalysis>,
    sensitivity_map: Map<OpId, TileSensitivities>,
    error_budgets:   Map<OpId, TileErrorBudgets>,
    metadata:        AnalysisMetadata,    // method, timing, version
}
```

Hash key = `blake3(checkpoint_hash || target_id || calibration_id)`. Cache lookup is O(1) via sled; cache *hit* skips analysis entirely. Cache *miss* runs the full pipeline and stores the result.

## Reuse across LoRAs

LoRA fundamentally violates "weights are constants." Three LoRA modes (see [10-lora.md](10-lora.md)) interact with analysis:

- **Pinned-base mode**: analyse the base; flag LoRA-touchable layers; selection respects the flag. Same bundle, same cache key.
- **Per-LoRA recompile**: the LoRA-merged checkpoint is a different `checkpoint_hash` → different bundle. Hours of analysis per LoRA. Right answer for tenant deployments.
- **LoRA-aware specialization** (research milestone, Phase 4): analyse the *family* of LoRA-perturbed checkpoints; the bundle records combined error margins. Currently a research bet, not a v1 commitment.

## Caching machinery

The analysis bundle store sits behind the `BlobStore` trait (see [09-storage.md](09-storage.md)). sled stores `(hash, path)` pairs; the actual bundles live on local disk + R2. A miss triggers compute; a partial result (in-flight) triggers a wait-with-deduplication so two compilers running concurrently don't both redo the analysis.

## What the user sees

```
$ smid analyze \
    --ir         ./smid-cache/llama-3-8b/module.smid-ir \
    --target     h100-sxm-80gb \
    --calibration ./calibration/llama-3-mixed.cal \
    --target-quality "MMLU drop ≤ 0.5%" \
    --out        ./analysis-bundles/

[hit cache?] no — fresh inputs
[1/3] Weight-structure analysis: 96 tensors, ~70B params
       96/96 tensors analysed in 1h 47m on 64 vCPU
[2/3] Sensitivity analysis: gradient method, calibration set 'llama-3-mixed' (4096 prompts)
       12 min on 8× A100
       Empirical refinement on top 256 tiles: 18 min
[3/3] Error budget allocation: target='MMLU drop ≤ 0.5%' → per-tile budgets ranged [1e-6, 1e-2]

Wrote analysis-bundles/3a4f...c2.bundle (1.8 GB)
Cache key: 3a4f...c2 (checkpoint=llama-3-8b, target=h100-sxm-80gb, calibration=llama-3-mixed)
```

## Why this stage exists

Without analysis, selection has nothing to optimize against. Without sensitivity scores, every tile has to be treated as if it's high-sensitivity, and aggressive approximations are unsafe. Without the per-tile error budget, the constrained-optimization formulation in selection has no constraint to be constrained by. Analysis is the load-bearing stage that converts "the model is fixed" into "we know which parts of it tolerate which approximations."

## Open questions deferred to Phase 2

- **Cross-tile error compounding.** The naive assumption is that per-tile errors compose additively; in practice they sometimes compound pathologically across the depth of the network. Mitigation: global validation on calibration set after selection (mandatory — see [06-selection.md](06-selection.md)). If the global check fails despite local budgets being met, selection backtracks.
- **Distribution shift in calibration.** A calibration set drawn from a different distribution than production traffic produces miscalibrated budgets. Mitigation: production-traffic sampling tooling, continuous fingerprint re-validation in deployment ([12-evaluation.md](12-evaluation.md)).
- **Numerical noise in gradient sensitivity.** A 70B model run in fp16/bf16 has gradient noise that swamps small sensitivity differences. Mitigation: average across multiple calibration batches; consider fp32 sensitivity passes for small models.
