# 06 — Selection

Selection is the constrained optimization stage. Given the analysis bundle (per-tile error budgets) and the algorithm library (cost / error / applicability per algorithm per op), selection picks **one algorithm per op** to minimize total cost while satisfying every constraint.

## Formulation

```
minimize:    Σ_op cost(algo[op], op, target)
subject to:  applicability(algo[op], op, ctx) = true                  for all op
             local_error(algo[op], op, weights) ≤ error_budget[op]    for all op
             global_quality(graph) ≥ target_quality
             algo[op] ∈ candidates(op)                                  for all op
```

Discrete optimization over a graph with O(10⁴–10⁵) ops and ~5–20 candidates per op. NP-hard in the general case; tractable in practice because:

- Most ops are *similar* (the same matmul shape recurs hundreds of times — once per layer × N layers).
- Per-op error budgets are *local*; only global quality couples them.
- Cost is *additive*; no global cost-couplings.
- Most ops have a clear cost ordering across candidates (the cheapest one usually fits the budget).

## Three solver strategies

The labels below — *first-iteration / second-iteration / third-iteration* — are **the solver's own iteration count**, not the project's `v0.x` version tags. Mapping to project phases:

| Solver iteration | Project phase | Project tag |
|---|---|---|
| First — greedy + backtracking | Phase 2 | `v0.3` |
| Second — ILP for small subgraphs | Phase 6+ (post-GA, customer-pull driven) | `v1.1+` |
| Third — learned policy | Phase 6+ (research-grade) | `v1.x+` |

### First iteration — Greedy with backtracking (Phase 2 / `v0.3`)

Pick cheapest algorithm per op that satisfies the local error budget. Then validate global quality on the calibration set. If global validation passes, ship. If it fails, identify the worst contributors (highest individual error contribution) and tighten their local budgets / re-select.

```text
loop {
    for op in topological_order(graph) {
        algo[op] = cheapest_passing_local_budget(op, library, budget[op]);
    }
    let q = run_calibration(graph, algo);
    if q ≥ target_quality { break; }
    let worst = top_k_error_contributors(graph, algo);
    for op in worst {
        budget[op] /= 2;        // halve their error budget
        // next iteration will pick a more conservative algorithm
    }
    if iteration > max_iter { fail("no feasible assignment"); }
}
```

Fast (minutes per recompile after the first). Suboptimal vs. a global ILP. Good enough for `v1.0` — proven empirically that greedy + backtrack hits within ~10% of ILP on toy graphs.

### Second iteration — ILP for small subgraphs, greedy stitching (Phase 6+)

Identify connected subgraphs of "interesting" ops (matmul + attention + softmax patterns), formulate the per-subgraph selection as an ILP, solve with `coin-or-cbc` or `highs`. Stitch subgraph solutions greedily across boundaries.

Better quality, longer compile time. **Post-GA, customer-pull driven** per [roadmap/phase-6-post-ga.md](roadmap/phase-6-post-ga.md). Not blocking v1.0.

### Third iteration — Learned policy (Phase 6+)

Train a policy network (small transformer, attention over op nodes) to propose algorithm assignments, validated by exact evaluation on the calibration set. Research-grade. Useful primarily for cases where the cost model is mis-specified relative to actual hardware behaviour.

## Output

Selection produces an **annotated graph**: a copy of the IR where each op has a concrete algorithm choice plus the parameters that algorithm needs (codebooks, low-rank factors, polynomial coefficients, sparse masks). This is what compilation consumes.

```text
SelectionResult {
    schema_version: u32,
    annotated_ir:   Map<OpId, AlgorithmChoice>,
    parameters:     Map<OpId, AlgorithmParameters>,
    cost_estimate:  TotalCostBreakdown,
    quality_check:  CalibrationResult,
    metadata:       SelectionMetadata,    // solver, iterations, time
}
```

## The global validation step is mandatory

Even when every per-op error budget is satisfied locally, **errors compound across depth in ways that local analysis can miss**. Two specific failure modes we've seen in early experiments:

1. **Layer-wise drift.** A small bias error on an early matmul gets amplified through residual streams.
2. **Distribution shift.** Calibration set captures average-case behaviour; rare prompt patterns trigger different sensitivities.

The global validation step (full forward pass on the calibration set, comparison to exact reference) catches both. If it fails, backtracking is the right answer; we never ship a binary that fails the calibration check it was compiled against.

## Caching

The annotated graph is cached by `(analysis_bundle_hash, algorithm_library_version, target_id, solver_settings)`. Re-selecting against an unchanged bundle and library is a cache hit. The cache lives behind the `BlobStore` trait (see [09-storage.md](09-storage.md)).

## What the user sees

```
$ smid select \
    --bundle  ./analysis-bundles/3a4f...c2.bundle \
    --target  h100-sxm-80gb \
    --solver  greedy-backtrack \
    --out     ./selection/

[1/3] Greedy pass: 11,328 ops assigned in 4.7 s
       Estimated cost: 1.41× exact-everywhere baseline ÷ 4.18× = 3.0× speedup
[2/3] Calibration validation: pass
       MMLU drop: 0.31% (target ≤ 0.5%) ✓
       HellaSwag drop: 0.18% ✓
       GSM8K drop: 0.42% ✓
[3/3] Wrote selection/3a4f...c2-h100.selection (4.2 MB)

Cost breakdown (estimated):
  matmul          (8,192 ops)  → 41% LUT-PQ, 38% sparse+lowrank, 21% exact-spec
  attention       (1,024 ops)  → 64% sliding-window, 22% Performer, 14% FlashAttn-v3
  softmax         (1,024 ops)  → 80% poly-deg-5, 20% exact-fp16
  ...
```

## Open questions

- **Cost model accuracy.** First-pass cost models are static analytical estimates; reality has cache effects, contention, etc. Phase 4 plan: calibrate the cost model against actual measurements on each target SKU.
- **Solver choice escalation.** When does a graph deserve the ILP cost? Heuristic: graphs where greedy backtracks more than 3 times.
- **Pareto-cost vs. Pareto-quality.** The current formulation minimizes cost subject to a quality floor. Some users may want the inverse — maximize quality subject to a cost ceiling. Recompile-different-target-quality is currently the workaround; v1.x exposes the inverse formulation as an option.
