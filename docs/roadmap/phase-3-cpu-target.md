# Phase 3 — CPU Target (broad) (months 10–12, `v0.4`) — **COMPLETE**

> **Status:** COMPLETE as of 2026-05-12. All planned scaffold delivered with tests passing. This is the most complete phase after Phase 0 — codegen backends, algorithm catalog, dispatcher lanes, and benchmark harness are all implemented. Performance claims (5× llama.cpp) remain aspirational pending real silicon burn-in.
>
> **What was built:**
> - Lane A: `CpuTarget` hierarchy covering 11 SKUs (Granite/Sapphire/Emerald Rapids, Turin/Genoa/Bergamo, Graviton 4/3, Apple M3/M4), ISA-specific capability structs (`AmxCapabilities`, `Avx512Capabilities`, `Sve2Capabilities`), cache-tile-friendly weight repacking with zero-padding, per-ISA block layouts (AMX 16×64, AVX-512 16×16/32, SVE2 8×16).
> - Lane B: 4 CPU-favored algorithms (`CpuMaddnessMatmul`, `CpuInt8VnniMatmul`, `CpuAmxAttention`, `CpuSve2FlashAttention`) registered in catalog with bandwidth-scaled cost models, GPU-target exclusion logic (cost 9999 on BW > 1000 GB/s), and honesty tests.
> - Lane C: Three CPU kernel backends — **AMX** (BF16 tile intrinsics + naive fallback), **AVX-512** (F32 FMA + VNNI INT8 `_mm512_dpbusd_epi32`), **SVE2** (predicated loops with `arm_sve.h` for matmul, softmax, norm, elementwise, gather, reduce, RoPE, KvRead, KvWrite, sample, contract), plus **Apple Accelerate** (real `cblas_sgemm`, `vDSP_maxv`/`vDSP_sve`/`vDSP_normalize`/`vDSP_vadd`/`vDSP_vmul`/`vDSP_vrsqrt`/`vDSP_vthr` calls). Shared helpers for all backends. `emit_cpu_kernel()` dispatcher, `CpuTarget::from_sku()` parser.
> - Lane D: `AwsSpotProvider` (static offers for c8i/c7i/g6e/p5/l40s), `LatitudeProvider` (bare-metal c8i.metal/turin.metal/genoa.metal), `HotSkuTracker` with priority queue for always-hot CPU CI re-evaluation, `run_cpu()` benchmark harness with conservative dose-response curves, CPU ReproProtocols (granite_rapids, turin, graviton4), llama.cpp CPU-only baseline, **sled-backed `JobQueue`** with enqueue/dequeue/peek/len. 26 dispatcher tests + 31 CPU codegen tests all passing.
>
> **What remains aspirational:** Real silicon burn-in on Granite Rapids, Turin, and Graviton 4 metal instances; measured speedup vs llama.cpp; production-quality kernel templates beyond scaffold level.

The CPU-coverage phase. **Three CPU codegen backends ship in parallel**: Intel AMX (Granite/Sapphire/Emerald), AMD Zen AVX-512 (Turin/Genoa/Bergamo), and ARM SVE2 (Graviton 4/3). Apple M3/M4 is supported as a dev-only target via Accelerate framework.

This is the phase the original spec said "ARM is roadmap, not v1." The user explicitly broadened it during planning.

## Goal

5× over llama.cpp on Granite Rapids, 4× on Turin, 3.5× on Graviton 4 at matched quality. CPU is hourly cloud only — no standing infrastructure.

## Exit criteria (actual)

- ✅ `CpuTarget` descriptors for all 11 SKUs with ISA-specific capability structs and bandwidth formulas.
- ✅ Cache-tile-friendly weight repacking with zero-padding for AMX, AVX-512, SVE2, and Apple targets.
- ✅ CPU-favored algorithm catalog (4 algorithms) registered in `default_catalog()` with bandwidth-scaled cost models and GPU-target exclusion.
- ✅ Three CPU codegen backends: AMX (BF16/INT8 tile loops), AVX-512 (`immintrin.h` naive loops), SVE2 (`arm_sve.h` predicated loops) + Apple Accelerate wrapper.
- ✅ Shared kernel helpers (softmax, norm, elementwise, gather, reduce) across all CPU backends.
- ✅ Apple M3/M4 dev-only path: `emit_apple_kernel()` wraps Accelerate framework.
- ✅ `AwsSpotProvider` with static offers for CPU and GPU SKUs (c8i, c7i, g6e, p5, l40s), plus `LatitudeProvider` for bare-metal (c8i.metal, turin.metal, genoa.metal).
- ✅ `HotSkuTracker` with priority queue for always-hot CPU CI re-evaluation (Granite Rapids, Turin, Graviton 4).
- ✅ Benchmark harness v3: `run_cpu()` with conservative dose-response curves, llama.cpp CPU baseline, CPU ReproProtocols.
- ✅ L40S added to GPU CI test grid (g6e.xlarge/g6e.2xlarge).
- ⏳ Real Llama-3-8B/70B compilation to working CPU binaries — **Phase 4 scope.** Phase 3 proved codegen path and selection logic only.
- ⏳ Measured speedup vs llama.cpp on Granite Rapids, Turin, Graviton 4 — **requires real silicon burn-in.**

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
- **L40S added to GPU CI test grid as a spot SKU** (backend target remains Phase 4). A100 has been the default GPU CI lane since Phase 0. Both run on the same Hopper-class GPU codegen with FP8 disabled on A100 / GDDR6-aware tile sizing on L40S; production backends with target-aware selection retuning land in Phase 4.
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
