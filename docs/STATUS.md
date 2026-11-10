# Status

Updated 2026-11-10.

Smid is an Apache-2.0 **research library project** with an optional lab harness.
The commercial throughput thesis is **retired**. Do not claim Smid is faster
than vLLM.

Positioning: [ECOSYSTEM](ECOSYSTEM.md).

## Retained paired evidence (Qwen2.5-7B / L4)

Same-host, exact-quality protocol. Primary historical target was ≥1.7× tuned
vLLM on `throughput-batch-8`.

| Measurement | Smid | vLLM | Ratio | Quality |
|---|---:|---:|---:|---:|
| batch 1 exact (`b28a…`) | 15.93 tok/s | 17.43 tok/s | 0.914× | matched |
| batch 8 single-pass (`5477…`) | 33.54 tok/s | paired baseline | below gate | matched |
| batch 8 split-K=8 median | 36.09 tok/s | ~101.4 tok/s | **0.356×** | 100 / 100 |
| policy run (`187a…`) | 33.57 tok/s | 101.47 tok/s | 0.331× | 100 / 100 |

Headline: best retained batch-8 ratio is **0.356×**. The product gap from that
row to the old 1.7× gate is about **4.8×**.

Detailed `progress/runs` and `progress/iterations` journals were removed from
the working tree; recover them from Git history
([progress/README](../progress/README.md)).

## What ships in-tree

| Surface | Contents |
|---|---|
| **Libraries (default build)** | ingest → IR → analysis → exact selection → CUDA → `.smid` → runtime / eval / bench |
| **Lab (`ops/`, opt-in)** | campaigns, storage, orchestrate, Vast, `smid-lab`, xtask |

## Open research questions

1. Where does the remaining ~4.8× gap go under Nsight attribution?
2. Is the exact-bf16 L4 batch-8 target above the memory-bandwidth floor for
   this protocol?
3. Which IR / bundle / eval boundaries are worth publishing as standalone
   crates for other projects?
