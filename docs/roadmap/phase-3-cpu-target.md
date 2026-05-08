# Phase 3 — CPU Target (broad) (months 10–12, `v0.4`)

The CPU-coverage phase. **Three CPU codegen backends ship in parallel**: Intel AMX (Granite/Sapphire/Emerald), AMD Zen AVX-512 (Turin/Genoa/Bergamo), and ARM SVE2 (Graviton 4/3). Apple M3/M4 is supported as a dev-only target via Accelerate framework.

This is the phase the original spec said "ARM is roadmap, not v1." The user explicitly broadened it during planning.

## Goal

5× over llama.cpp on Granite Rapids, 4× on Turin, 3.5× on Graviton 4 at matched quality. CPU is hourly cloud only — no standing infrastructure.

## Exit criteria

- Llama-3-8B and Llama-3-70B compile to CPU binaries for each of the three CPU backends.
- AMX backend (Granite primary): ≥ 5× llama.cpp on `chat-mixed` and `long-context-decode` workloads.
- Zen AVX-512 backend (Turin primary): ≥ 4× llama.cpp.
- SVE2 backend (Graviton 4 primary): ≥ 3.5× llama.cpp.
- Genoa: ≥ 3× llama.cpp (no AMX → win comes from LUT + low-rank + INT8).
- Apple M3/M4 dev-only path: works for development; produces correct output; no production claim.
- Same `Algorithm` trait + selection logic; only Lane C diverges per ISA.

## Per-lane deliverables

### Lane A

- CPU-aware bundle layout: weight repacking for cache-tile-friendly layout per ISA.
- Per-target capability descriptors:
  - `Intel { amx: { bf16, int8, fp16? }, ddr_channels, ddr_speed_mts, sockets, cores }`
  - `Amd { avx512: Full | DoublePumped, ddr_channels, ddr_speed_mts, sockets, cores }`
  - `Arm { sve2_pipes: u8, sve_width_bits: u32, sockets, cores }`
- Same ingestion path; the IR doesn't change.

### Lane B

- CPU-favoured algorithm catalogue:
  - LUT-matmul implementations (gather + add; CPU is the cheaper home for these).
  - INT8/VNNI matmul paths.
  - SVE2 FlashAttention-port.
  - AMX-tile-friendly attention.
- Per-ISA kernel templates: AMX (BF16/INT8/FP16), Zen AVX-512 (VNNI), SVE2.
- Selection retuned per CPU cost model (different bandwidth / compute ratios).

### Lane C — splits into three sub-teams

#### (i) AMX backend

- Cranelift v0 baseline; clang+intrinsics for AMX hot kernels.
- `clang -O3 -march=native -mamx-tile -mamx-bf16` (and `-mamx-fp16` on Granite).
- Granite Rapids primary; Sapphire/Emerald compat (cpuid-guarded).
- NUMA-aware scheduler; multi-socket TP via shared memory.

#### (ii) Zen AVX-512 backend

- Cranelift v0 baseline; clang+intrinsics for AVX-512.
- `clang -O3 -march=znver4` (Genoa/Bergamo) and `-march=znver5` (Turin).
- VNNI for INT8 GEMM paths.
- Genoa's LUT-matmul story is the differentiated win (no AMX → no compute cheat → algorithmic wins shine).

#### (iii) SVE2 backend

- Cranelift v0 baseline; clang+intrinsics for SVE2.
- `clang -O3 -march=armv8.6-a+sve2 -mtune=neoverse-v2`.
- Graviton 4 primary; Graviton 3 compat (V1 is single-pipe, V2 is 4-pipe).

#### Apple M3/M4 dev path

- Wraps Accelerate framework's `BNNS_*` and `vDSP_*`; only used in pre-merge dev tests.

### Lane D

- Benchmark harness v3: llama.cpp on every CPU SKU with matched config (same threads, same KV size, same quant); cross-target llama.cpp CUDA + Metal builds for sanity.
- Head-to-head reports per CPU SKU.
- AWS spot lanes wired into dispatcher (`AwsSpotProvider` impl).
- Latitude.sh hourly bare metal lane (`LatitudeProvider` impl) for `.metal`-required tests.
- **L40S GPU CI coverage opens** as a less-common spot SKU (A100 has been the default test lane since Phase 0). Both run on the same Hopper-class GPU codegen with FP8 disabled on A100 / GDDR6-aware tile sizing on L40S; production backends with target-aware selection retuning land in Phase 4.
- **Always-hot CPU CI re-evaluated at end of phase** based on measured run-volume. If we're crossing the ~150 test-hours/SKU/month threshold, we revive the Hetzner lane.

## Critical path

```
Lane A: CPU bundle layout + capability descriptors  → all backends
Lane B: per-ISA algorithm tuning                     → all backends
Lane C: three backend sub-teams in parallel          → end-of-phase integration
Lane D: AWS spot + Latitude.sh dispatcher + bench v3 → all backends
```

Lane C's three sub-teams are the parallelism multiplier. They share Lane A's bundle format and Lane B's algorithm catalogue but diverge on codegen.

## Risks

- **Three backends in parallel is real engineering scope.** Mitigation: the algorithm library (Lane B) is target-independent so the math doesn't multiply; only Lane C scales out, and within Lane C the per-ISA work is well-isolated.
- **Granite Rapids on cloud (AWS c8i, Azure c8) may have spotty inventory through 2026.** Mitigation: Latitude.sh fallback for Granite; AWS spot for Sapphire/Emerald which are mature.
- **Apple AMX intrinsics are undocumented.** Mitigation: we use Accelerate framework's high-level entry points (`BNNS_*`, `vDSP_*`) instead of trying to reverse-engineer the AMX ISA; this limits the dev path's performance but keeps it correct.
- **AMD Bergamo is AWS-only.** Mitigation: use AWS spot exclusively.
- **AVX-512 stable in Rust intrinsics, AMX still nightly-only.** Mitigation: `cc-rs` + clang for AMX; Rust intrinsics for AVX-512 / SVE2.

## Out of Phase 3 scope

- Granite Rapids 2-socket NUMA at scale — gated on `numa-test` label, not blocking.
- LoRA — Phase 4.
- B200 codegen — Phase 4 (begins).
- Hybrid CPU+GPU — Phase 5.

## See also

- [../targets/cpu-x86-intel.md](../targets/cpu-x86-intel.md).
- [../targets/cpu-x86-amd.md](../targets/cpu-x86-amd.md).
- [../targets/cpu-arm.md](../targets/cpu-arm.md).
- [../development/cpu-dev.md](../development/cpu-dev.md).
- [phase-2-approximation.md](phase-2-approximation.md).
- [phase-4-lora-prod.md](phase-4-lora-prod.md).
