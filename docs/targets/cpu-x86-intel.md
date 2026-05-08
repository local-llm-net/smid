# Targets — Intel x86 (AMX backend)

Single backend covers Granite Rapids (P0), Sapphire Rapids (P0 compat floor), and Emerald Rapids (P1).

## SKUs

### Granite Rapids (Xeon 6th gen P-core, 6900 series) — `v0.4` primary

- Up to 128 P-cores per socket (6900P series)
- AVX-512 + **AMX with FP16** (vs. Sapphire/Emerald's AMX-BF16/INT8 only)
- **12-channel** DDR5-6400 → ~614 GB/s, or MRDIMM-8800 → ~844 GB/s — **2.7× Sapphire's bandwidth**

**Year:** Q3 2024 (P-core); Q1 2025 (E-core Sierra Forest is a separate line, not in scope).
**Cloud:** AWS m8i, c8i (May 2026); Azure Granite Rapids tier; GCP C4.
**Why P0:** The 12-channel + MRDIMM is a step-change for memory-bound decode. AMX-FP16 means we can keep activations in FP16 throughout the megakernel without BF16 accumulator dance. Granite is the **CPU target most likely to embarrass GPUs on small-model inference** (think: 7B-class models at moderate batch).

### Sapphire Rapids (Xeon 4th gen, 8400/8500 series) — `v0.4` compat

- Up to 60 P-cores per socket
- AVX-512 + **AMX (BF16, INT8)**. 16 tile registers, 8 KB tile RAM, TMUL ops do 16×16×64 INT8 or 16×16×32 BF16 per cycle per core
- 8-channel DDR5-4800, ~307 GB/s per socket

**Year:** January 2023.
**Why P0 compat:** Largest deployed AMX base in 2026. Every major cloud (AWS m7i/c7i, Azure Dv5/Ev5, GCP C3) defaulted to Sapphire in 2023–2024. **llama.cpp uses AMX poorly** (sustained ~30% of peak); 3–5× wins are realistic.

### Emerald Rapids (Xeon 5th gen, 8500 series refresh) — `v0.4`/`v0.5` free with Sapphire

- Up to 64 P-cores
- Same AMX as Sapphire (BF16, INT8). No FP16
- 8-channel DDR5-5600, ~358 GB/s per socket

**Year:** December 2023.
**Why free:** Backend is identical to Sapphire — same AMX ISA, same tile sizes. A Smid binary built for Sapphire runs on Emerald, just slightly faster due to memory bandwidth. Effectively a free target.

## Why one backend covers all three

The AMX TMUL contract is the same. Granite adds AMX-FP16 (cpuid-guarded at runtime; `amx_fp16` flag); the rest of the kernel logic is shared. Emerald has identical tile sizes / ISA to Sapphire. Memory bandwidth differs — that's a per-SKU cost-model parameter.

Concretely, the cost model carries:

```text
TargetCpuIntel {
    amx_modes:  EnumSet { Bf16, Int8, Fp16 },   // Granite has Fp16; Sapphire/Emerald don't
    ddr_channels: u8,                            // 8 or 12
    ddr_speed_mts: u32,                          // 4800 / 5600 / 6400 / 8800 (MRDIMM)
    cores_per_socket: u32,
    sockets: u32,
    cache: { l1d, l2, llc },
    ...
}
```

Selection retunes per SKU. Fundamentally the same algorithm picks; tile sizes and accumulator types shift.

## Codegen approach

- **Cranelift v0** for routine code paths.
- **`cc-rs` + clang** for AMX hot kernels — emit `.c` with intrinsics, compile with `clang -O3 -march=native -mamx-tile -mamx-bf16` (and `-mamx-fp16` on Granite). LLVM's autovectorizer beats hand-Rust intrinsics for big TMUL loops.
- **AMX intrinsic stability** — full AMX intrinsics in `std::arch` are still nightly-only as of early 2026. We use `clang` for AMX exclusively until Rust stabilizes.
- **`cpufeatures` crate** for runtime feature detection; binaries dispatch on detected SKU.

## Multi-socket NUMA

NUMA-aware scheduler emits per-socket pinning + per-socket weight replication. KV cache lives in RAM with shared-memory tensor parallel between sockets. Bandwidth limits decode hard, which is exactly why CPU-favoured algorithms (LUT, gather-bound) are valuable.

Multi-socket deployments are gated on a `numa-test` workflow label in CI; not every PR runs against 2-socket boxes.

## Performance hopes

- vs llama.cpp on Sapphire (AMX): aim for 3–5× decode throughput at matched quality.
- vs llama.cpp on Genoa (no AMX) — different doc, different backend.
- vs llama.cpp on Granite with MRDIMM-8800: aim for 5–8× — the bandwidth lift compounds with algorithmic wins.

These are aim numbers; real numbers come from [13-benchmarks.md](../13-benchmarks.md).

## Test hardware

| Provider | Granite | Sapphire | Emerald |
|---|---|---|---|
| AWS spot | `c8i` (best path) | `c7i` | `c7i` later steppings |
| Azure | rolling | mature | mature |
| GCP | C4 | C3 | C3 |
| Latitude.sh | rolling | yes (`m4.metal.large`) | rolling |

Bare metal needed only for MRDIMM-8800 micro-benchmarks, full PMU, multi-socket NUMA. Otherwise virtualized cloud is fine — KVM/Nitro expose AMX since 2023.

See [../development/cpu-dev.md](../development/cpu-dev.md).

## See also

- [cpu-x86-amd.md](cpu-x86-amd.md) — AMD x86 (Zen AVX-512 backend); separate from the AMX backend.
- [cpu-arm.md](cpu-arm.md) — ARM (SVE2 backend).
- [hardware-matrix.md](hardware-matrix.md) — full ranked matrix.
