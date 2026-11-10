# Now

Updated 2026-11-10. Operational source of truth; raw history lives under
`progress/`.

## Status

Smid is an **experimental Apache-2.0 research prototype**. The commercial
throughput product thesis is **retired**.

Original gate: ≥1.7× pinned tuned vLLM for Qwen2.5-7B / L4 /
`throughput-batch-8` at exact quality. Best retained Smid ratio: **0.356×**.
Do not describe Smid as faster than vLLM.

Literature and market assessment:
[commercial-relevance-survey](research/commercial-relevance-survey.md).

## Evidence, not narrative

| Retained measurement | Smid | vLLM | Ratio | Quality |
|---|---:|---:|---:|---:|
| batch 1 exact, run `b28a…` | 15.93 tok/s | 17.43 tok/s | 0.914x | matched |
| batch 8 single-pass, run `5477…` | 33.54 tok/s | paired baseline | below gate | matched |
| batch 8 split-K=8 median | 36.09 tok/s | about 101.4 tok/s | 0.356x | 100 / 100 |
| latest policy run `187a…` | 33.57 tok/s | 101.47 tok/s | 0.331x | 100 / 100 |

L0–L3 readiness does not change the ratio and must not be presented as a
product win.

## Immediate work

1. Keep the tree buildable, licensed, and honestly documented for OSS.
2. Prefer measurement and reusable components over new kernel bets.
3. Optional Wave D attribution (Nsight / saturation) is research-only and
   still precedes any optimization hypothesis.
4. Design-partner / commercial sales work is out of scope.

## Foundation already landed (Waves A–C)

Exact-only selection, L4 target identity, capability manifest, embedded
policy/selection summary, presigned campaign transfers, and removal of the
legacy dispatcher crate from the workspace (and now from the tree).

## Risks

- Exact decode remains memory-bandwidth bound; large exact speedups over a
  tuned vLLM baseline may be physically unavailable on L4.
- Platform compilers (for example Together Compiler) automate specialization
  that a one-shot bundle cannot match operationally.
- vLLM adapter semantics remain unfinished.
- Historical paid-run evidence lives in `progress/`; treat it as archive, not
  a live product dashboard.
