# Status

Updated 2026-11-10.

Smid is an Apache-2.0 **research testbed**. The commercial throughput thesis is
retired. Do not claim Smid is faster than vLLM.

## Retained paired evidence (Qwen2.5-7B / L4)

| Measurement | Smid | vLLM | Ratio | Quality |
|---|---:|---:|---:|---:|
| batch 1 exact (`b28a…`) | 15.93 tok/s | 17.43 tok/s | 0.914× | matched |
| batch 8 single-pass (`5477…`) | 33.54 tok/s | paired baseline | below gate | matched |
| batch 8 split-K=8 median | 36.09 tok/s | ~101.4 tok/s | **0.356×** | 100 / 100 |
| policy run (`187a…`) | 33.57 tok/s | 101.47 tok/s | 0.331× | 100 / 100 |

Raw run/iteration markdown was removed from the working tree in the research
restructure; recover detail from Git history (`progress/runs/`,
`progress/iterations/`).

## Surface that remains

- **Libraries (default build):** ingest → IR → analysis → exact selection → CUDA → `.smid` → runtime/eval/bench
- **Lab (`ops/`, opt-in):** layer campaigns, paired L4 protocol, attribution, cost-capped orchestrate

## Open research questions

1. Where does the remaining ~4.8× gap go under Nsight attribution?
2. Is the exact-bf16 L4 batch-8 gate above the memory-bandwidth floor?
3. Which bundle/IR boundaries are worth extracting as standalone libraries?
