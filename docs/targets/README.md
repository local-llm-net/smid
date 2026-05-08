# Targets

Smid is **target-parameterized**: same compile pipeline, same algorithm-library trait, but different per-target cost models, different algorithm subsets registered, different code generators. The same model compiled for an H100 and for a Granite Rapids socket produces *two different binaries* with *different algorithm choices*.

This directory documents each target family.

| Doc | Family | Backend status |
|---|---|---|
| [hardware-matrix.md](hardware-matrix.md) | The ranked matrix. | Reference. |
| [hardware-matrix.tsv](hardware-matrix.tsv) | Machine-readable copy. | Reference. |
| [gpu-nvidia.md](gpu-nvidia.md) | H100 / H200 / B200 / GB200 / A100 / L40S. | v0.1 (H100), v0.2 (H200), v0.5 (A100, L40S, B200), v1.0 (B200 GA), v1.1 (GB200). |
| [gpu-amd.md](gpu-amd.md) | MI300X / MI325X. | v1.1+. ROCm work is real but tractable. |
| [cpu-x86-intel.md](cpu-x86-intel.md) | Granite Rapids / Sapphire / Emerald (AMX backend). | v0.4. |
| [cpu-x86-amd.md](cpu-x86-amd.md) | Turin / Genoa / Bergamo (Zen AVX-512 backend). | v0.4. |
| [cpu-arm.md](cpu-arm.md) | Graviton 3/4 (SVE2 backend); Apple M-series (dev-only); Grace (hybrid post-v1). | v0.4 (Graviton); v1.0 (hybrid). |

## The `Target` type

Internally, each SKU is one config row mapping into:

```rust
struct Target {
    arch:        Arch,             // Cuda{sm:90}, X86{amx:On, avx512:Full}, Arm{sve2:V2}, ...
    memory:      MemoryHierarchy,  // HBM / DDR sizes; cache levels; bandwidth
    interconnect: Option<Interconnect>,  // NVLink / Infinity Fabric / UPI / none
    capabilities: TargetCapabilities,    // FP8? FP4? AMX-FP16? SVE2 vector len?
    cost_model_params: CostModelParams,  // calibrated against measured kernels
}
```

Adding a new SKU within a known architecture is a config addition. Adding a new architecture (Blackwell tensor cores, ROCm CDNA3, RISC-V) is ~one quarter of work for a new MMA/codegen backend.

## Per-target ranking principle

Hardware priority is not "biggest fleet by GPU count." It's:

1. **Inference TAM** (∑ $-spend served on the SKU).
2. **Wins-vs-baseline gap** — older SKUs have larger gaps because they lack FP8 fallback; newest SKUs have less headroom because vendor stacks already capture more peak.
3. **Test-rig accessibility on vast.ai / RunPod / AWS spot** — can we develop and CI against it cheaply?
4. **Engineering effort** — toolchain maturity (CUDA + tensor cores ≫ ROCm; Sapphire AMX ≫ Graviton SVE2).

See [hardware-matrix.md](hardware-matrix.md) for the full ranked table.

## Hybrid deployments (v1.0)

A "hybrid" deployment compiles different ops to different targets in one binary:

- Embedding lookup + sampling on CPU (cheap, latency-tolerant)
- Transformer body on GPU (compute-heavy)

**This is in scope for v1.0** (Phase 5 Lane C). Earlier phases ship homogeneous deployments only. (Note: this overrules the original spec drafts which had hybrid deployment in v1.1+; the roadmap brought it forward to v1.0 GA.)

## See also

- [../07-compilation.md](../07-compilation.md) — how the compiler uses `Target`.
- [../05-algorithm-library.md](../05-algorithm-library.md) — algorithm tagging by target applicability.
- [../adr/0006-target-parameterisation.md](../adr/0006-target-parameterisation.md) — the rationale.
