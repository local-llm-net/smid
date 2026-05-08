# Targets — NVIDIA GPUs

The dominant inference platform of 2026. Smid's primary GPU effort lives here.

## SKUs in scope

### H100 (SXM / PCIe / NVL) — `v0.1` primary

| Variant | Compute (BF16/FP16 dense) | FP8 | HBM | Mem BW | NVLink |
|---|---|---|---|---|---|
| H100 SXM 80GB | 989 TFLOPS | 1,979 TFLOPS | 80 GB HBM3 | 3.35 TB/s | 4th gen, 900 GB/s |
| H100 PCIe 80GB | 756 | 1,513 | 80 GB HBM3 | 2.0 TB/s (HBM2e in some skus) | 600 GB/s bridge |

**Year:** 2022 launch, 2023–2026 mass deployment.
**Cloud rates (May 2026 indicative):** SXM ~$2.50–$4.00 on-demand, ~$1.20–$1.50 spot. PCIe slightly cheaper.
**Why P0:** Largest single-SKU inference fleet on the planet. Mature CUDA toolchain. Cheapest test hardware on vast.ai. **TensorRT-LLM is conservative on long-context decode → 2–3× headroom.**

Megakernel fusion + per-head attention selection + weight compression target the long-context decode regime where current stacks leave the most performance.

### H200 — `v0.2` fast-follow on the same backend

Same GH100 die as H100. Differences are pure memory:

- 141 GB HBM3e (vs 80 GB), 4.8 TB/s (vs 3.35 TB/s)
- +43% capacity, +43% bandwidth
- Identical compute (989 BF16, 1,979 FP8)
- Same NVLink 4 (900 GB/s)

Effectively a free additional target — different memory hierarchy parameters in the cost model, identical codegen path. The +43% HBM bandwidth shifts the bandwidth-vs-compute crossover, which means **different selection-stage choices** for long-context decode (more aggressive megakernel, less aggressive recomputation).

**Year:** 2024. **Cloud rates:** ~$3.00–$4.50 on-demand, ~$2.00 spot.

### A100 (SXM 40 GB / 80 GB) — `v0.5` primary

- 312 TFLOPS BF16/FP16. **No FP8.**
- 40 GB or 80 GB HBM2e, 1.55–2.04 TB/s
- NVLink 3, 600 GB/s

**Year:** 2020 launch, hundreds of thousands deployed 2020–2023, still in production at hyperscalers and EU/Asian sovereign clouds. **Cloud rates:** $0.80–$2.00 on-demand, **$0.40–$0.60 spot** — by far the cheapest test hardware.

**Why P1, surprisingly:** (a) Cheap test hardware on vast.ai, (b) huge installed base running cost-sensitive inference (transcription, embeddings, classification, small-model serving). **No FP8 means the Smid value-prop is sparsity + LUT + low-rank + INT8 — the pure-algorithmic wins**, which is exactly the differentiated Smid story. A100 is the cleanest "show the algorithmic wins" demo target because there's no easy FP8 cheat to fall back on.

### L40S — `v0.5` primary

- 362 TFLOPS BF16, 733 FP8
- 48 GB **GDDR6** (not HBM!), 864 GB/s — bandwidth-poor relative to compute
- No NVLink, PCIe-only

**Year:** 2023. **Cloud rates:** $0.80–$1.50 on-demand, $0.40 spot.

**Why P1:** L40S is uniquely **compute-rich relative to memory bandwidth** — exactly the regime where Smid's structural-compression algorithms (PQ-LUT, low-rank decomp) have largest wins because they trade compute (cheap on L40S) for bandwidth (scarce). Best demo target for the algorithmic-wins story. Megakernel fusion + weight compression on L40S is a highly defensible win story.

### B200 — `v0.5` codegen begins, `v1.0` GA

- Blackwell architecture, two reticle-limited dies linked via NV-HBI
- 2,250 TFLOPS BF16/FP16, 4,500 FP8, **9,000 FP4 (E2M1)** — first Blackwell tensor cores natively support FP4
- 192 GB HBM3e, 8 TB/s
- NVLink 5, 1.8 TB/s per GPU (2× H100)

**Year:** 2024 announce, 2025 volume, 2026 mass deployment.
**Cloud rates (May 2026, scarce):** $5–$8 on-demand, ~$3.50 spot. Inventory will be limited until mid-2026.

**Why FP4 is a Smid-shaped target:** Most stacks support FP4 but conservatively — they don't aggressively choose FP4 per-tile based on calibration. Smid's selection stage can decide FP4 vs FP8 vs FP16 per-tile based on sensitivity. Clean 1.5–2× win on top of the B200's hardware-level uplift.

Blackwell tensor-core ISA differs from Hopper (different MMA shapes), so B200 codegen is a separate backend, not a config addition. ~1 quarter of work.

### GB200 NVL72 — `v1.1+`

- Rack-scale: 72 B200s + 36 Grace CPUs on one NVLink-switch fabric, treated as one accelerator
- 720 PFLOPS FP8 (sparse) / 1,440 PFLOPS FP4 (sparse) per rack
- 13.5 TB HBM, 576 TB/s aggregate; 30 TB unified with Grace LPDDR

**Year:** 2025 volume, 2026 scaling.
**Cloud rates:** mostly committed-capacity to AI labs and hyperscalers; on-demand $80–$120/hr per GPU equivalent on neoclouds.

**Why P2:** GB200 NVL72 is mostly *training* in 2026; inference doesn't fully exploit rack-scale NVLink yet. The interesting Smid angle is **single-rack 405B/671B-class inference with all weights HBM-resident and tensor-parallel-via-NVLink-switch rather than RDMA**. But that's a small handful of customers (Anthropic, OpenAI, xAI, Meta, Google, a few sovereigns). Not a beachhead market — fast-follow once those customers buy outcome-based inference.

## What we share across the family

**Shared codegen path** (Hopper + Ada): H100, H200, A100 (with FP8 disabled), L40S all use the same `cudarc`-based loader, the same `nvcc` + CUTLASS template flow, the same megakernel fusion logic. Differences live in the `Target` config (memory hierarchy, FP8 availability, NVLink topology) and in the cost model (calibrated per SKU).

**Separate codegen path** (Blackwell): B200 / GB200 use different MMA shapes; FP4 selection per-tile is an additional optimization step that Hopper-class targets don't have. ~30% of compiler code is Blackwell-specific.

## Test hardware

| SKU | vast.ai | RunPod | Lambda | CoreWeave | Notes |
|---|---|---|---|---|---|
| H100 SXM | ✅ ($1.50–$2.00 spot) | ✅ | ✅ | ✅ | Plentiful |
| H100 PCIe | ✅ ($1.20) | ✅ | ✅ | ✅ | Plentiful |
| H200 | Limited | ✅ | ✅ | ✅ | Hyperscaler-skewed |
| B200 | Rare | Limited | ✅ | ✅ | $5–$8 on-demand only |
| A100 80GB | ✅ ($0.60 spot) | ✅ | ✅ | ✅ | Plentiful |
| A100 40GB | ✅ ($0.40 spot) | ✅ | ✅ | ✅ | **Default test lane.** |
| L40S | ✅ ($0.40–0.60) | ✅ | ✅ | ✅ | Plentiful |

vast.ai is the primary CI substrate for the GPU lane (cheapest spot), with RunPod as fallback. See [../development/vastai-workflow.md](../development/vastai-workflow.md).

## Out of scope (NVIDIA GPUs)

- **Volta V100, Turing T4** — pre-Ampere; insufficient compute for modern LLMs. We don't bother.
- **Workstation cards (RTX 4090 / 5090)** — interesting for hobbyists; not commercially relevant for inference. Possibly a community-supported config someday.
