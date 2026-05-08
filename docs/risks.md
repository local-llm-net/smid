# Risks

What can go wrong, and what we do about it.

## R1 — Calibration set is fragile

**Risk:** A bad calibration set produces a Smid binary that looks fine on benchmarks and fails on production traffic. This is the single biggest deployment risk.

**Mitigations:**

- Production-traffic sampling tooling (Phase 5 deliverable).
- Continuous fingerprint re-validation in deployment ([12-evaluation.md](12-evaluation.md)).
- Conservative default budgets — calibration uncertainty translates to tighter budgets, not optimistic ones.
- Aggressive documentation pushing users away from default calibration sets in production ([11-calibration.md](11-calibration.md)).
- The compiler refuses to ship a binary whose global validation fails ([06-selection.md](06-selection.md)).

## R2 — Algorithm library is permanently incomplete

**Risk:** Models keep changing. New architectures (MoE, SSM, multimodal) need new algorithms. We will always be behind some workload.

**Mitigations:**

- Extensible `Algorithm` trait; new algorithms register in via inventory.
- Clear contribution model (internal first, possibly external later).
- Roadmap covers MoE / SSM in v1.1+; we're explicit about scope.

## R3 — Compile time becomes a bottleneck for iteration

**Risk:** Multi-hour compiles slow the team's own development. A 70B model takes ~48 hours from cold cache.

**Mitigations:**

- Aggressive caching — analysis bundle is content-addressed by checkpoint hash; reusing across recompiles is the default ([adr/0007-content-addressed-bundles.md](adr/0007-content-addressed-bundles.md)).
- Incremental compilation when possible (per-tile re-selection on calibration change).
- Dev-mode that uses exact-only fast path for inner-loop iteration on 8B models.
- Phase 0/1/2 inner loops stay on 8B; 70B is exercised at phase boundaries.

## R4 — NVIDIA is a moving target

**Risk:** New GPUs (B200, future) have new primitives that change algorithm trade-offs. We can't keep up.

**Mitigations:**

- Target abstraction parameterised over hardware capabilities ([adr/0006-target-parameterisation.md](adr/0006-target-parameterisation.md)).
- New GPUs are config additions or, in the worst case, new codegen backends with shared scheduling/fusion logic.
- Realistically ~1 quarter per generation; fits the roadmap budget.

## R5 — LoRA-aware specialization may not be tractable

**Risk:** If the Phase 4 sensitivity benchmark reveals that LoRA perturbations break too many algorithm choices, we're stuck with pinned-base or per-LoRA-recompile.

**Mitigations:**

- Both fallback modes are still valuable; the third option is the differentiator if it works.
- We commit to publishing the sensitivity-benchmark results regardless of outcome.
- The roadmap is explicit that v0.5 ships either way; LoRA-aware spec is a research-gated bonus.

## R6 — Quality evals are inadequate

**Risk:** Standard benchmarks (MMLU, HellaSwag, etc.) miss the failure modes that matter in production.

**Mitigations:**

- Custom-eval framework ships in Phase 2 ([12-evaluation.md](12-evaluation.md)).
- Quality fingerprint embedded in every binary; runtime can re-validate against it on demand.
- Production-traffic-derived calibration sets minimize the gap between eval and production.

## R7 — Market timing

**Risk:** TensorRT-LLM, vLLM, SGLang are all improving fast. The 3–5× gap may close to 1.5–2× by the time we ship v1.

**Mitigations:**

- Ship v0.2 fast — exact wins are real and immediate, don't wait for the full vision.
- Algorithm-substitution wins (Phase 2) are *fundamentally different* from incremental kernel optimization; baselines closing the implementation gap doesn't close the algorithmic gap.
- Continuous benchmarking against pinned baselines tracks the gap precisely; we'll know quarterly if the wedge is shrinking ([13-benchmarks.md](13-benchmarks.md)).

## R8 — Compounding errors across approximations

**Risk:** Per-op error budgets assume errors don't compound pathologically across the graph. They sometimes do.

**Mitigations:**

- Global validation on calibration set is mandatory after selection.
- Backtracking is mandatory if global quality fails despite local budgets being met ([06-selection.md](06-selection.md)).
- Hessian sensitivity (more expensive but more accurate) is opt-in for high-stakes deployments.

## R9 — sled stagnation

**Risk:** sled hasn't shipped a stable release since 2021. If it gets worse, we're stuck on a stale dep.

**Mitigations:**

- `BlobStore` trait abstraction; migration to redb is a half-day ([adr/0004-sled-with-blobstore-trait.md](adr/0004-sled-with-blobstore-trait.md)).
- The cache workload (read-heavy, large opaque values, hash keys) is sled's good lane; we're unlikely to hit the worst-case bugs.

## R10 — Broad CPU coverage is a real engineering scope

**Risk:** Three CPU backends in parallel in Phase 3 (AMX / Zen AVX-512 / SVE2) is more work than the spec originally scoped (Sapphire-only with ARM as roadmap). The user broadened it during planning.

**Mitigations:**

- The algorithm library (Lane B) is target-independent; only Lane C scales out.
- Within Lane C, the per-ISA work is well-isolated (separate sub-teams).
- Apple M3/M4 is dev-only — we're not paying for a fourth backend.
- The roadmap is explicit: the scope expansion is a real cost; the v0.4 timing reflects it.

## R11 — B200 supply on vast.ai

**Risk:** B200 inventory on spot markets stays scarce through 2026. Phase 4 codegen development is bottlenecked on test hardware.

**Mitigations:**

- Budget extra on-demand spend for B200 development.
- Use H200 for most of pre-Phase-4 testing; only escalate to B200 for FP4-specific work.
- Crusoe / RunPod fallback for B200 if vast.ai supply is consistently zero.

## R12 — Customers find production failure modes we missed

**Risk:** Always. Every new customer surfaces something the testing didn't.

**Mitigations:**

- 4-week co-development with each new customer in Phase 4–5.
- Customer PRs become regression tests.
- Quality fingerprint validation is mandatory for production deployments.
- Tenant-deployment docs surface the common failure modes upfront.

## R13 — License decision delayed

**Risk:** We defer the license decision to v1.0. If we wait too long, contributors and customers ask without a clear answer.

**Mitigations:**

- LICENSE placeholder is honest about the deferral.
- Decision committed by mid-Phase-5; ADR documents the trade-offs.
- Strategic decision intentionally late — we want to know what we have first.

## R14 — Team velocity vs. roadmap

**Risk:** 18 months from v0.1 to v1.0 is an aggressive plan. Slippage is the norm in compiler projects.

**Mitigations:**

- Phase × swimlane structure means slip in one lane doesn't block others.
- Critical-path callouts surface dependencies explicitly.
- Each phase has a measurable exit criterion; we know if we're on track.
- Phase 0–2 are conservative scoping; Phase 3+ aggression is contingent on phases 0–2 landing on time.

## R15 — Cost of CI grows faster than expected

**Risk:** Approximate algorithms in Phase 2 add many algorithm variants; the test grid grows; CI cost balloons.

**Mitigations:**

- `$/successful-test` is the lead metric; tracked daily.
- Per-PR cost cap ($50 hard limit pre-v1).
- AWS Budgets alarm for the CPU lane.
- vast.ai bid limits for the GPU lane.
- Routine PRs run smoke-only; full grid on releases.

## See also

- [00-vision.md](00-vision.md).
- [roadmap/README.md](roadmap/README.md).
- [adr/](adr/) — load-bearing decisions, each with its own consequences section.
