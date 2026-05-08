# Targets — AMD x86 (Zen AVX-512 backend)

Single backend covers Turin (P0), Genoa (P0 compat), and Bergamo (P1). **No AMX** on any AMD x86 SKU through 2026 — Smid wins here through algorithmic substitution (LUT-matmul on gather-fast cores), not tile multiplication.

## SKUs

### Turin (EPYC 5th gen, 9005 series) — `v0.4` primary

- Up to 192 Zen 5 cores (Turin Dense, 9965), or 128 Zen 5 (Turin classic)
- **AVX-512 full-width** (Zen 5 doubled the FP units vs. Zen 4). Double the AVX-512 throughput vs Genoa
- No AMX
- 12-channel DDR5-6000, ~576 GB/s per socket. Up to 9 TB max RAM

**Year:** Q4 2024.
**Why P0:** Full-width AVX-512 makes Turin the strongest non-AMX CPU for inference. The Smid story on Turin vs. Granite Rapids: **Granite wins on AMX-shaped workloads (large batch BF16 GEMM); Turin wins on memory bandwidth and core count for memory-bound decode and high-concurrency embedding serving.** Two different stories — Smid handles both with the same algorithm library, different selection.

### Genoa (EPYC 4th gen, 9004 series) — `v0.4` compat

- Up to 96 Zen 4 cores per socket
- AVX-512 — but **double-pumped 256-bit** (two AVX2 cycles per AVX-512 op). Real AVX-512 from a software perspective; throughput is half a true 512-bit unit but power efficiency is good
- No AMX
- 12-channel DDR5-4800, ~460 GB/s per socket — actually **higher than Sapphire**

**Year:** November 2022.
**Why P2 → P0 compat:** No AMX means BF16 GEMM on Genoa runs at ~1/3 the throughput of equivalent Sapphire AMX. But:

- Genoa has more memory bandwidth than Sapphire, so memory-bound decode is competitive.
- AVX-512 with VNNI gives reasonable INT8 throughput.
- **Maddness-style LUT matmul is genuinely competitive on Genoa** because the LUT path is gather-bound, not compute-bound. AMD's gather instructions are fast; the LUT story works.

This is **the differentiated win story for Genoa**: not "we beat Granite on AMX-heavy workloads" (we don't, Granite has AMX), but "we beat llama.cpp on Genoa by leveraging gather-fast Zen 4 cores with LUT matmul." Different story, real customer value.

### Bergamo (9754, cloud-native Zen 4c) — `v0.4` compat

- Up to 128 Zen 4c cores per socket — denser, lower clocks, smaller cache
- AVX-512 (same double-pumped as Genoa)
- No AMX
- Same memory as Genoa (12ch DDR5-4800)

**Year:** June 2023.
**Cloud:** AWS m7a, c7a (huge fleet), Google C3D.
**Why P3 → P0 compat:** Bergamo is the value tier — many cores, no AMX, runs cloud-native workloads. Inference is typically not the priority workload on these machines, but **embeddings serving** at scale is, and Smid wins on embeddings via aggressive batched LUT matmul. Niche but real.

## Why one backend covers all three

The AVX-512 ISA is the same; what differs is throughput per cycle (full vs double-pumped) and core count. Selection retunes per SKU based on:

```text
TargetCpuAmd {
    avx512_throughput: AvxThroughput,     // FullWidth | DoublePumped
    cores_per_socket: u32,
    sockets: u32,
    ddr_channels: u8,                      // 12
    ddr_speed_mts: u32,                    // 4800 / 6000
    l3_per_ccx: u64,
    has_vnni: bool,
    ...
}
```

The codegen path is the same; selection prefers wider tiles on Turin and tighter tiles on Genoa/Bergamo to match cache.

## Codegen approach

- **Cranelift v0** for routine.
- **`cc-rs` + clang** for AVX-512 hot kernels — `clang -O3 -march=znver4` (Genoa/Bergamo) / `znver5` (Turin). Clang's vectorizer is well-tuned for both.
- **VNNI** instructions for INT8 GEMM paths.
- LUT-matmul kernel implementations are the differentiated piece — gather + accumulate, sized to fit L1.

## Performance hopes

- vs llama.cpp on Genoa: aim for 3–4× decode (LUT + low-rank wins compound on top of Smid's exact specialization).
- vs llama.cpp on Turin: aim for 4–5× (full-width AVX-512 widens the lead).
- vs llama.cpp on Bergamo: aim for embeddings-throughput 5×+ at batch 1024.

## Test hardware

| Provider | Turin | Genoa | Bergamo |
|---|---|---|---|
| AWS spot | `c8a`, `m8a` (when GA) | `c7a` | `m7a`, `c7a` (huge fleet) |
| Azure | rolling | mature (Easv5/6) | yes |
| GCP | rolling | C3D | none |
| Latitude.sh | rolling | `c5.metal` | not as a distinct SKU |

Bergamo is **AWS-best practically** — Hetzner / Latitude don't carry it. AWS spot is the only cheap path.

See [../development/cpu-dev.md](../development/cpu-dev.md).

## See also

- [cpu-x86-intel.md](cpu-x86-intel.md) — Intel AMX backend.
- [cpu-arm.md](cpu-arm.md) — ARM (Graviton) SVE2 backend.
- [hardware-matrix.md](hardware-matrix.md).
