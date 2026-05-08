# Hardware Matrix

The ranked list of SKUs Smid targets. The criteria are not "biggest fleet by GPU count" but **commercial gain**: where the inference dollars actually live, weighted by how much of Smid's 3–5× cost-gap claim is reachable on each SKU.

Ranking criteria, in order of weight:

1. **Inference TAM** — ∑ $-spend served on the SKU.
2. **Wins-vs-baseline gap** — older SKUs (A100, L40S) have larger gaps because they lack FP8 fallback; newest SKUs (B200) have less headroom because vendor stacks already capture more peak.
3. **Test-rig accessibility** on vast.ai / RunPod / AWS spot — can we develop and CI against it cheaply?
4. **Engineering effort** — toolchain maturity (CUDA + tensor cores ≫ ROCm; Sapphire AMX ≫ Graviton SVE2).

A machine-readable copy is at [hardware-matrix.tsv](hardware-matrix.tsv). The markdown is canonical; the TSV is regenerated from it.

## Top of the table

| SKU | Year | Peak BF16/FP16 TFLOPS | Peak FP8 TFLOPS | Peak FP4 TFLOPS | HBM/RAM (GB) | Mem BW (GB/s) | Cloud $/hr (low–high) | Spot $/hr (low) | Inference $-spend share | Smid priority | First phase |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H100 SXM 80GB | 2022 | 989 | 1,979 | — | 80 | 3,350 | $2.50–$4.00 | $1.20 | 38% | **P0** | v0.1 |
| H100 PCIe 80GB | 2022 | 756 | 1,513 | — | 80 | 2,000 | $2.00–$3.00 | $0.70 | (incl. above) | **P0** | v0.1 |
| H200 SXM 141GB | 2024 | 989 | 1,979 | — | 141 | 4,800 | $3.00–$4.50 | $2.00 | 17% | **P0** | v0.2 |
| A100 SXM 80GB | 2020 | 312 | n/a | — | 80 | 2,039 | $1.20–$2.00 | $0.60 | 9% | **P1** | v0.5 |
| A100 SXM 40GB | 2020 | 312 | n/a | — | 40 | 1,555 | $0.80–$1.50 | $0.40 | (incl. above) | **P1** | v0.5 |
| L40S | 2023 | 362 | 733 | — | 48 (GDDR6) | 864 | $0.80–$1.50 | $0.40 | 4% | **P1** | v0.5 |
| B200 SXM 192GB | 2025 | 2,250 | 4,500 | 9,000 | 192 | 8,000 | $5.00–$8.00 | $3.50 | 22% (B200+GB200) | **P1** | v0.5 begin / v1.0 GA |
| GB200 NVL72 (per GPU) | 2025–26 | 2,250 | 4,500 | 9,000 | 192 | 8,000 | $80–$120 (per-GPU equivalent) | n/a | (above) | **P2** | v1.1+ |
| MI300X | 2023 | 1,307 | 2,615 | — | 192 | 5,300 | $2.50–$4.50 | $1.80 | 7% (MI300X+MI325X) | **P2** | v1.1+ |
| MI325X | 2024 | 1,307 | 2,615 | — | 256 | 6,000 | $3.00–$5.00 | $2.00 | (above) | **P3** | v1.1+ |
| Granite Rapids (top SKU) | 2024 | ~9 BF16 (AMX) | 18 INT8 (AMX) | n/a | up to 6 TB DDR5 | 614 (12ch DDR5-6400) / 844 (MRDIMM-8800) | $0.50–$1.80 (per socket) | $0.10–$0.20 (AWS c8i) | 3% (CPU total) | **P0 CPU** | v0.4 |
| Sapphire Rapids (top SKU) | 2023 | ~6 BF16 (AMX) | 12 INT8 (AMX) | n/a | up to 4 TB DDR5 | 307 | $0.30–$1.20 | $0.05–$0.10 (AWS c7i) | (CPU total above) | **P0 CPU** | v0.4 |
| Emerald Rapids (top SKU) | 2023 | ~6.5 BF16 (AMX) | 13 INT8 (AMX) | n/a | up to 4 TB DDR5 | 358 | $0.30–$1.20 | $0.05–$0.10 (AWS c7i) | (above) | **P1 CPU** | v0.4 |
| Turin (EPYC 9005, top SKU) | 2024 | ~5 BF16 (AVX-512) | n/a | n/a | up to 9 TB DDR5 | 576 | $0.50–$2.00 | $0.09 (AWS c8a) | (above) | **P0 CPU** | v0.4 |
| Genoa (EPYC 9004, top SKU) | 2022 | ~3 BF16 (AVX-512 ½) | n/a | n/a | up to 6 TB DDR5 | 460 | $0.30–$1.50 | $0.08 (AWS c7a) | (above) | **P0 CPU compat** | v0.4 |
| Bergamo (EPYC 9754) | 2023 | ~4 BF16 (AVX-512 ½) | n/a | n/a | up to 6 TB DDR5 | 460 | $0.40–$1.80 | $0.08 (AWS c7a) | (above) | **P1 CPU** | v0.4 |
| Graviton 4 | 2023 | ~3 BF16 (SVE2) | INT8 dot | n/a | unified | varies | $0.30 | $0.06 (AWS c8g) | (above) | **P0 CPU** | v0.4 |
| Graviton 3 | 2022 | ~1.5 BF16 (SVE) | INT8 dot | n/a | unified | varies | $0.30 | $0.05 (AWS c7g) | (above) | **P1 CPU** | v0.4 |
| Apple M3/M4 | 2023–24 | varies (Accelerate AMX) | n/a | n/a | unified, very high BW | 546–800 | n/a (dev only) | n/a | n/a | **dev only** | v0.4 |

Notes:
- **A100 plays two roles** in the roadmap: (i) it is the **default test substrate** from Phase 0 onward (cheapest spot on vast.ai; Phase 0–3 binaries built for H100 run on A100 in compatibility mode via the same Hopper-class backend with FP8 disabled), and (ii) it becomes a **first-class production backend** with target-aware selection retuning in v0.5 (Phase 4). The "first phase" column reflects role (ii). See [../development/vastai-workflow.md](../development/vastai-workflow.md) and [../development/cost-model.md](../development/cost-model.md).
- B200 numbers are dense FP8 (4,500); the 9 PFLOPS marketing figure is sparse. FP4 dense ≈ 9,000 TFLOPS, sparse ≈ 18,000.
- H100/H200 share the same compute die; H200 only changes the memory subsystem (HBM3e). Both share the same Smid backend; H200 retunes selection for higher BW.
- MI300X HBM is huge (192 GB) — the strongest argument for it is single-GPU 70B+ at FP16 without tensor parallel.
- Granite Rapids P-core SKUs add FP16 to AMX (Sapphire/Emerald only had BF16 + INT8).
- Sapphire / Granite "FLOPS" are per-socket aggregate of all AMX-capable cores running TMUL — sustained throughput is typically 50–70% of peak.
- All cloud rates are May 2026 indicative; verify before any external claim.

## 2026 inference $-spend split (estimated)

| Hardware class | Share | Comment |
|---|---|---|
| H100 (SXM/PCIe) | ~38% | Still largest single class, declining slowly |
| H200 | ~17% | Rapidly growing, eating H100 share for new workloads |
| B200 / GB200 | ~22% | Lion's share of new 2025–26 deployments |
| A100 | ~9% | Long tail, value tier |
| L40S | ~4% | Inference-tuned, small but growing |
| AMD MI300X/MI325X | ~7% | Mostly Azure + Meta + Oracle |
| CPU (x86 + ARM) | ~3% | Embeddings, classification, small models |

The B200/GB200 share is climbing ~3 points/quarter. By the time Smid v1.0 ships (late 2027 if the roadmap holds), the split will be roughly:

- H100 ~25%
- H200 ~15%
- B200+GB200 ~40% — **largest single bucket**
- A100 ~5%
- L40S ~5%
- AMD ~10%
- CPU ~3%

This is why **B200 codegen has to land by v1.0** even though H100 is the v0.x beachhead.

## Where Smid wins biggest by SKU

- **L40S**: compute-rich, bandwidth-poor (GDDR6). Smid's bandwidth-saving algorithms (PQ-LUT, low-rank, sparse) trade compute (cheap) for bandwidth (scarce). Best demo target for the algorithmic-wins story.
- **A100**: no FP8 means no easy "we bought a free 2× from a new dtype" cheat. Smid wins must come from sparsity + LUT + low-rank + INT8 — pure algorithmic wins, the cleanest demonstration of the thesis.
- **CPU (any)**: always memory-bound. Smid wins more on CPU than on GPU in relative terms (5×+ over llama.cpp is realistic on Granite Rapids).
- **H100/H200 long-context decode**: TensorRT-LLM is conservative there; megakernel fusion + per-head attention specialization captures real headroom.
- **B200 FP4 selection**: per-tile FP4-vs-FP8-vs-FP16 selection on Blackwell tensor cores. Stacks support FP4 conservatively; Smid's calibrated per-tile choice is the differentiated capability.

## Cost-per-token sensitivity by workload

| Workload | Cost-sensitivity | Smid value-prop strength |
|---|---|---|
| Mass-market chat APIs | Extreme | **Highest** — $0.001/Mtok matters at trillion-token scale |
| Coding agents | High | High — long contexts, decode-bound |
| Internal enterprise LLM (RAG, summarization) | Medium | Medium — they pay for SLA more than for tokens |
| Embeddings / classification | High | Medium volume, CPU path matters here |
| Voice / realtime | Medium-High | High — latency-bound, exact-quality matters |
| Research / fine-tuning eval | Low | Low — they tolerate inefficient stacks |
| On-device (edge) | Extreme | v1.1+ direction |

## Memory-bandwidth-bound vs compute-bound

- **Decode (autoregressive token generation):** universally memory-bandwidth-bound at batch ≤ 16. Every byte saved on weight reads is a token/sec gained. **Largest win regime.**
- **Prefill (long-context):** compute-bound. FlashAttention v3 + tensor cores are well-tuned. Smid wins are 1.2–1.5× from megakernel fusion eliminating activation HBM traffic, plus per-head attention specialization.
- **CPU inference:** always memory-bound. Smid wins more here in relative terms.

## Production vs research split

- **Production:** H100 / H200 / B200 / MI300X / Granite Rapids / Sapphire / Turin. These are who pays for Smid.
- **Research:** A100, L40S, MI300X early-tier, all CPUs as eval hardware. These are who blogs about Smid.

The strategic implication: prioritize production targets for v1.0. Don't chase research-grade SKUs (older Volta V100, MI250X, Habana Gaudi) unless a customer asks.

## Smid roadmap by SKU

| Version | Months | New SKUs | Notes |
|---|---|---|---|
| v0.1 | 1–3 | H100 SXM/PCIe | Match TRT-LLM ±10% |
| v0.2 | 4–6 | H200 (free fast-follow) | 1.5–2× over TRT-LLM |
| v0.3 | 7–9 | (no new SKU) | 3× over TRT-LLM at <1% quality drop |
| v0.4 | 10–12 | Granite + Sapphire + Emerald + Turin + Genoa + Bergamo + Graviton 4/3 | 5× over llama.cpp on Granite |
| v0.5 | 13–15 | A100 + L40S; B200 codegen begins | Tenant deployments live |
| v1.0 | 16–18 | B200 GA | Public release |
| v1.1+ | 19+ | MI300X, MI325X, GB200 NVL72, Grace (hybrid), Graviton 5, Snapdragon X | Post-GA |

## Out of scope through v1.0

- MI325X (subsumed under MI300X backend post-GA)
- Older NVIDIA (V100, T4, RTX workstation) — pre-Hopper insufficient for modern LLMs
- Cerebras, Groq, SambaNova, Tenstorrent — interesting but commercially marginal
- Habana Gaudi — limited deployment
- IBM Power, Snapdragon X, RISC-V — aspirational; no CI provider rents them affordably
