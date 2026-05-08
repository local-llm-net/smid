# ADR 0006 — Target parameterisation

- Status: Accepted
- Date: planning phase

## Context

Smid supports multiple GPU and CPU SKUs. There are two architectural shapes:

1. **Unified.** One IR, one optimization pipeline, one codegen, target-aware throughout. Adding a new SKU is a config addition.
2. **Per-target compiler.** A separate compiler instance per backend, sharing nothing or sharing only the IR.

## Decision

**Unified, target-parameterised.** Same scheduling and fusion logic; different lowering passes per target. The compiler carries a `Target` value end-to-end; selection, codegen, packaging all consume it. Estimate ~70% of compiler code is shared across targets, ~30% is per-target.

## Consequences

### Positive

- **Adding a new SKU within a known architecture is a config addition.** New `Target` row + cost-model parameter calibration. No new code path.
- **Adding a new architecture is a localized change.** A Blackwell-tensor-core backend or an MI300X backend lands in `crates/smid-codegen-<arch>/` without touching the rest of the compiler.
- **One bug surface for the shared parts.** A scheduling bug fixed once benefits every target.
- **Algorithm library is target-aware via trait dispatch.** Each `Algorithm` declares per-target applicability and cost; the same algorithm can have different implementations registered for different targets.

### Negative

- **Cost-model calibration is per-SKU work.** We can't just declare "this is an H100" and have the cost model magically work; we calibrate against measured kernels per SKU. Ongoing maintenance.
- **The `Target` type accumulates fields over time.** Each new SKU might surface a capability we hadn't represented. Mitigation: the type is open-extension-friendly (new optional fields don't break existing targets).
- **Per-target test surface grows linearly with SKU count.** Phase 4+ this becomes real; we mitigate via the SKU-aware test orchestration in [../development/ci-pipeline.md](../development/ci-pipeline.md) — only relevant SKUs test on PRs; full grid runs on releases.

## The `Target` type

```rust
struct Target {
    arch:          Arch,                    // Cuda{sm:90}, X86{amx:On, avx512:Full}, Arm{sve2:V2}
    memory:        MemoryHierarchy,         // HBM/DDR sizes; bandwidth; cache levels
    interconnect:  Option<Interconnect>,    // NVLink / Infinity Fabric / UPI / none
    capabilities:  TargetCapabilities,      // FP8? FP4? AMX-FP16? SVE2 vector len?
    cost_model:    CostModelParams,         // calibrated per-SKU
}
```

The `Target` is the single source of truth. Selection consults it; codegen consults it; the runtime, after binary load, validates that the running hardware matches what the binary was built for.

## What changes per target

| Stage | Per-target work |
|---|---|
| Ingestion | Mostly target-independent; some target-aware bundle layout (CPU repacks weights for cache-tile-friendly layout). |
| Analysis | Fully target-independent at the weight-structure level; sensitivity scoring uses target-independent metrics. |
| Selection | Heavily target-aware; cost model and algorithm applicability differ per target. |
| Compilation (scheduling) | Target-aware; thread/block/warp on GPU vs. thread parallelism + NUMA on CPU. |
| Compilation (fusion) | Mostly target-independent at the planning stage; per-target validation. |
| Compilation (codegen) | Fully target-specific; this is the per-target backend. |
| Packaging | Target-tagged; a `.smid` binary knows what target it's for. |
| Runtime | Target-aware (loads cubin vs `.so`); but runtime code is shared. |

## Hybrid deployments (v1.0+)

A "hybrid" deployment compiles different ops to different targets in the same binary. The runtime carries multiple target sections and dispatches per-op. This is in scope for v1.0 (Phase 5 Lane C).

The architectural commitment: a `.smid` binary can carry multiple `(target, code, packed_data)` sections. The runtime detects available hardware on boot and picks the right section per op.

## Alternatives considered

### Per-target compiler instances

Maintained as separate codebases sharing only the IR. Considered for "we can move faster on each target." Rejected because the bug-surface argument runs the other way: a bug in scheduling or fusion would have to be fixed N times.

### Target-untyped compiler with runtime dispatch

The compiler emits "generic" code that branches on target capabilities at runtime. Considered for portability. Rejected because we lose the entire AOT story — the point of Smid is "compile for *this specific deployment*"; runtime dispatch undoes the specialization.

### MLIR's `gpu` + `nvvm` dialect approach

Offload target-specific lowering to MLIR. Considered seriously; rejected per ADR 0001's deferral of MLIR.

## Future revisit criteria

- If we accumulate so many targets that 30% per-target code grows to 60%+, the architecture isn't paying off and we should revisit.
- If Blackwell + Hopper diverge enough at the codegen level that they're effectively separate compilers, we may split in v2.

## See also

- [adr/0001-mlir-vs-custom-ir.md](0001-mlir-vs-custom-ir.md).
- [../07-compilation.md](../07-compilation.md).
- [../targets/README.md](../targets/README.md).
