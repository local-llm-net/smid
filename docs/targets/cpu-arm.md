# Targets — ARM CPUs

Single backend covers Graviton 4 (P0), Graviton 3 (P0 compat). Apple M-series is dev-only via Accelerate framework. NVIDIA Grace is post-v1, hybrid-only.

## SKUs

### AWS Graviton 4 — `v0.4` primary

- Neoverse V2 cores, 96 cores per socket
- SVE2 128-bit width × 4 pipes per core (effective 512-bit aggregate)
- BF16 instructions, INT8 dot product
- 12ch DDR5-5600, dominant in 2024–2026 AWS fleets

**Year:** late 2023.
**Cloud share:** dominant on AWS — `c8g` / `m8g` / `r8g` instances, huge spot pools, very cheap (~$0.04–$0.10/hr per core-hour equivalent).
**Why P0:** Graviton inference is a real and growing workload (Anthropic uses Graviton for embeddings; many AWS-native customers default to it for cost). SVE2 codegen is mature; toolchain (LLVM, ACL) is well-supported.

### AWS Graviton 3 — `v0.4` compat

- Neoverse V1 cores, 64 cores per socket
- SVE 256-bit (one pipe), BF16 instructions
- 8ch DDR5-4800

**Year:** 2022.
**Why compat:** Same backend as Graviton 4 with different cost model parameters (different vector width per cycle).

## Apple M3/M4 — dev-only

- AMX-style accelerator (undocumented, accessed via Accelerate framework)
- Neural Engine separate (16-core, INT8)
- Unified memory, very high bandwidth (M3 Ultra 800 GB/s, M4 Max 546 GB/s)

**Why dev-only:** No CI provider rents Apple Silicon affordably. EC2 Mac (`mac2-m2.metal`) has a 24-hour minimum that kills hourly economics. We support Apple as a developer-experience target — devs running pre-merge tests locally — not as a production deployment target.

The Apple AMX path uses Accelerate framework's `BNNS*` and `vDSP*` interfaces. This path is *not* shipped in production binaries; it's a development helper.

## NVIDIA Grace — `v1.1+` hybrid only

- Neoverse V2 cores, 72 per Grace CPU
- Used in GH200 (Grace + H100), GB200 (Grace + 2× B200) superchips. Always paired with NVIDIA GPUs

**Why P3:** Grace is interesting only in **hybrid mode**: embedding + sampling on Grace, transformer body on the attached GPU, NVLink-C2C cache-coherent at 900 GB/s. The hybrid runtime infrastructure itself ships in v1.0 (with x86 CPU + Hopper/Blackwell GPU combos), but Grace-specific support waits for v1.1+ because the test hardware is GH200/GB200-only. See [README.md](README.md).

## Snapdragon X (Oryon) — aspirational

- Windows-on-ARM laptops
- Custom Oryon cores, NPU
- **Not a server target.** Mentioned only because some on-device inference customers will ask.

## IBM Power10 / Power11 — aspirational

- IBM-only; expensive enterprise context
- VSX instructions; some BF16 support in Power10
- Aspirational; not in v1 or v1.1.

## RISC-V — aspirational

- Tenstorrent Ascalon-class server cores
- Vector extensions (RVV 1.0)
- Aspirational; Tenstorrent loaner program is the only realistic source of test hardware.

## Why one Graviton backend works

Graviton 3 and 4 share Neoverse-class cores with SVE/SVE2. Vector width differs (1 wide pipe on V1, 4 narrow pipes on V2) — that's a per-SKU cost-model parameter. The codegen path (SVE2 intrinsics via clang, Cranelift for non-SIMD code) is the same.

## Codegen approach

- **Cranelift v0** for routine code paths (Cranelift has aarch64 support, including RISC-V).
- **`cc-rs` + clang** for SVE2 hot kernels — `clang -O3 -march=armv8.6-a+sve2 -mtune=neoverse-v2`.
- **`cpufeatures` crate** for runtime detection (`detect_aarch64_feature!("sve2", "bf16", "i8mm")`).
- **Apple AMX** is the awkward one — undocumented intrinsics; we wrap `BNNS_*` from Accelerate framework via FFI for the dev-only path.

## Performance hopes

- vs llama.cpp on Graviton 4: aim for 3–4× decode throughput at matched quality. Graviton 4's 4× SVE2 pipes give us real compute headroom.
- vs llama.cpp on Graviton 3: aim for 2.5–3.5×. Single-pipe SVE is narrower; smaller wins.

## Test hardware

| SKU | Provider | Notes |
|---|---|---|
| Graviton 4 | AWS spot `c8g.4xlarge` | $0.06–$0.10/hr spot. AWS-only. |
| Graviton 3 | AWS spot `c7g.4xlarge` | $0.05–$0.08/hr spot. AWS-only. |
| Apple M3/M4 | local dev | Dev laptops only. |
| Ampere Altra | Latitude.sh, Hetzner | No SVE2 (Neoverse N1). Optional ARM baseline; limited Smid value. |
| Grace standalone | none readily | GH/GB200 superchip context only. v1.1+. |
| IBM Power | IBM TechZone | Aspirational. |
| RISC-V (Tenstorrent) | Tenstorrent loaner program | Aspirational. |

## See also

- [cpu-x86-intel.md](cpu-x86-intel.md) — Intel AMX backend.
- [cpu-x86-amd.md](cpu-x86-amd.md) — AMD Zen AVX-512 backend.
- [hardware-matrix.md](hardware-matrix.md).
