# Targets — AMD GPUs

`v1.1+` priority. ROCm work is real but tractable. The 192 GB HBM on MI300X is the killer feature.

## SKUs

### MI300X — `v1.1+`

- CDNA 3, 304 CUs, chiplet design (8× XCD on top of 4× IOD)
- 1,307 TFLOPS BF16/FP16, 2,615 FP8 — **on paper 30% faster than H100**
- **192 GB HBM3, 5.3 TB/s** — 2.4× H100's capacity, 1.6× H100's bandwidth
- Infinity Fabric, 896 GB/s per GPU; 8-GPU node only (no rack-scale switch fabric like NVLink)

**Year:** 2023 launch, 2024 volume, 2024–2025 deployed at scale (Microsoft Azure ND MI300X v5, Meta internal, Oracle Cloud).
**Cloud rates (May 2026):** $2.50–$4.50 on-demand, ~$1.80 spot.
**Estimated installed base:** 250k–500k units shipped through 2025.

**Why P2 in v1, urgent in v1.1:**
- Microsoft committed deployment is the single largest non-NVIDIA inference fleet in the world.
- ROCm 6.x is genuinely usable — PyTorch parity ~95%, vLLM has an MI300X path, Composable Kernels and Triton-on-ROCm work.
- **The 192 GB HBM is the killer feature** — single-GPU 70B FP16, single-GPU 405B INT4. Smid can show "single-GPU full-precision Llama-405B" stories that no H100/H200 can match (only B200 192 GB matches capacity at 3× the cost).

But:

- Toolchain is still 6–12 months behind CUDA in stability.
- Test hardware is **not on vast.ai** — TensorWave or AMD's own Instinct cloud are the main options.
- HIP codegen is *not* drop-in from CUDA for hand-tuned kernels — every megakernel needs porting.

### MI325X — `v1.1+`

- Same CDNA 3 die as MI300X, refreshed memory
- Identical compute (1,307 BF16, 2,615 FP8)
- **256 GB HBM3e, 6.0 TB/s** — even more capacity, faster

**Year:** 2024 launch, 2025 ramping.
**Why P3:** Backend is the same as MI300X. Capacity-bandwidth ratio shifts further toward "memory-rich"; Smid's bandwidth-saving algorithms are slightly less valuable but the use case is "compile a 671B DeepSeek/Llama-class model into 4 GPUs instead of 8."

## ROCm ecosystem (May 2026 read)

- **ROCm 6.3** is production-ready for inference. PyTorch nightly daily-tested on MI300X for >18 months.
- **vLLM, TGI, SGLang** all have MI300X paths with feature parity ~85–90% of CUDA.
- **Composable Kernels (CK)** is AMD's CUTLASS analog. Works but less familiar to most kernel engineers.
- **Triton-on-ROCm** is the more pragmatic path for new kernel work.
- **HIPIFY** mostly works for stock CUDA but breaks on PTX-inline kernels (which is most production inference code).

## Codegen approach

For v1.1, we plan:

- **HIP** for the runtime loader (analogue of `cudarc` — recommend `hipBLAS-FFI` direct or rolling our own thin wrapper).
- **AOT-emit `.hip.cpp`** files using **Composable Kernels** templates, compile with `hipcc`.
- **Triton-on-ROCm** as a faster-iteration path for non-megakernel ops.
- The MFMA tensor-core ISA differs from Hopper's MMA — separate codegen backend.
- HBM-aware tiling thresholds differ — separate cost-model calibration.

Estimated effort: ~3 quarters of work after the H100 path lands. Lane C dependency.

## Test hardware

| Provider | MI300X availability | Notes |
|---|---|---|
| vast.ai | ❌ | None as of May 2026 |
| RunPod | Limited | Some availability |
| Lambda | ❌ | Not as of May 2026 |
| CoreWeave | ❌ | Enterprise-only |
| **TensorWave** | ✅ | Primary spot source |
| AMD Instinct Cloud | ✅ | AMD's own platform |
| Microsoft Azure | ✅ | ND MI300X v5 family |
| Oracle Cloud | ✅ | Strong availability |

**Test hardware difficulty is real.** No vast.ai-equivalent for spot pricing means dev iteration is more expensive than for NVIDIA. Plan ~$3,000/month CI budget for the AMD lane during v1.1 development.

## What we explicitly defer

- **MI250X, older CDNA 2.** Smaller fleet, harder dev story, not commercially compelling.
- **AMD Radeon (RDNA workstation).** Hobbyist-only. Not in scope.
- **Multi-GPU MI300X tensor-parallel via Infinity Fabric.** Phase 6+ work; the per-GPU 192 GB makes single-GPU sufficient for many workloads.
