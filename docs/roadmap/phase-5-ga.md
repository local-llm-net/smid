# Phase 5 — GA (months 16–18, `v1.0`)

Public release. Public docs. Customer onboarding. SLA observability. B200 production-ready. Multi-GPU + hybrid CPU+GPU shipped. Case studies published.

## Goal

Smid v1.0 is generally available. The product is buyable.

## Exit criteria

- B200 GA: production-grade Blackwell backend with FP4 per-tile selection.
- Multi-GPU tensor-parallel codegen for H100/H200/B200 working with NCCL collectives scheduled at compile time.
- Hybrid CPU+GPU deployment shipping (embeddings + sampling on CPU, transformer body on GPU).
- Cross-target binary-pack format finalised (one binary, multiple target sections, runtime dispatches).
- Public docs published (this docs/ tree expanded for external readers).
- ≥ 3 customer case studies with named permission.
- SLA observability live: 99.9% availability target with measurable evidence.
- License decision made and documented (open core / source-available / proprietary — per [adr/0002-rust-everywhere.md](../adr/0002-rust-everywhere.md) and a new license ADR at GA).

## Per-lane deliverables

### Lane A

- Customer-onboarding tooling: `smid onboard` walks through "drop in your safetensors, get a binary" with diagnostic checkpoints at each stage.
- Checkpoint-import diagnostics: clear errors when something doesn't match (mismatched config / unrecognised arch / etc.).
- Multi-checkpoint deploy bundles: a single artifact that can serve multiple model variants.

### Lane B

- Algorithm coverage hardening: every algorithm in the library has CI test coverage including error-model honesty, applicability edges, and codegen correctness across all supported targets.
- Long-tail evals: extended eval suites for regression detection (BBH, AGIEval, GPQA Diamond — see [12-evaluation.md](../12-evaluation.md)).
- FP4 per-tile selection on B200 productionised (was research-grade in Phase 4; productionised here).

### Lane C

- **B200 GA**: production-grade Blackwell backend.
- Multi-GPU tensor-parallel codegen: NCCL collectives on GPU; shared-memory collectives on multi-socket CPU.
- Hybrid CPU+GPU deployment: per-op target dispatch in the runtime; NVLink-C2C cache coherence (when on Grace + GPU).
- Cross-target binary-pack format: one `.smid` carrying multiple target sections; runtime detects available hardware and dispatches.

### Lane D

- GA hardening: stress tests, soak tests, chaos tests.
- SLA observability: SLI/SLO definitions; alerting on drift; status page (internal).
- Public docs: this docs/ tree adapted for external readers; api reference; troubleshooting guide.
- Case studies: 3+ customers with named permission, published as anonymisable success stories first then named.

## Critical path

Phase 5 has fewer hard internal dependencies because the architecture is mature; the work is breadth-first.

The two real critical-path items:

- B200 GA depends on Phase 4 Lane C's B200 codegen having stabilised; if Phase 4 left B200 still flaky, the start of Phase 5 is a hardening sprint.
- Multi-GPU TP codegen depends on the NCCL integration being clean; budget early-phase risk margin.

## Risks

- **Customers find production failure modes.** Always. Mitigation: 4-week co-development with each new customer; their PRs become regression tests.
- **Multi-GPU NCCL bugs.** NCCL is mature but our schedule-collectives-at-compile-time approach is novel. Mitigation: extensive testing on 4×H100 / 8×H100 nodes via vast.ai or RunPod.
- **License decision causes friction.** Mitigation: surface options at the start of Phase 5; commit by mid-phase; document trade-offs in the ADR.
- **B200 supply still tight.** Mitigation: spend more on-demand budget; reduce B200-specific test fan-out cap; rely on H200 for most of CI.
- **Public docs surface gaps.** External eyes find issues internal eyes missed. Mitigation: invite a friendly external reviewer for a weeklong read-through pre-launch.

## Out of Phase 5 scope

- AMD MI300X — Phase 6+.
- GB200 NVL72 rack-mode — Phase 6+.
- MoE / SSM (Mamba) ingestion — Phase 6+.
- Edge / on-device — Phase 6+.

## See also

- [phase-4-lora-prod.md](phase-4-lora-prod.md).
- [phase-6-post-ga.md](phase-6-post-ga.md).
- [../12-evaluation.md](../12-evaluation.md).
- [../13-benchmarks.md](../13-benchmarks.md).
