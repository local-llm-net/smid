# Optimization methodology

Smid’s methodology opinion: **do not invent kernels before the end-to-end time
distribution is known.** Attribution is part of the ecosystem offer, not an
internal process footnote ([ECOSYSTEM](ECOSYSTEM.md)).

The commercial 1.7× gate is retired. Any further performance work is research
against a measured ledger and the remaining ~4.8× gap to that historical
target ([STATUS](STATUS.md)).

## 1. Freeze the protocol

The pinned model revision, bundle hash, policy hash, host, baseline engine
version, workload, request set, token limits, quality check, and acceptance
rules must be identical before and after a candidate. A protocol change starts
a new baseline. See [EVALUATION](EVALUATION.md).

## 2. Screen saturation, then attribute end-to-end time

Every paired run first captures the same measured-window GPU-busy and
memory-controller-active counters for Smid and the baseline. This cheaply
separates an idle / launch-bound candidate from one that keeps the device busy,
and prevents a paid profiler run from targeting the wrong workload.

```bash
cargo run -p xtask -- saturation validate --report <benchmark.json>
```

Missing telemetry fails closed. The screen does **not** satisfy the attribution
gate: `nvidia-smi` GPU busy is not SM occupancy, and memory activity is not
achieved HBM bandwidth.

Before another optimization batch, assign at least **90%** of measured Smid
time to named regions. Capture CPU launch gaps, host/device synchronization,
kernel duration, achieved occupancy, memory throughput, bytes moved, and launch
count. Useful references:

- [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [vLLM profiling guide](https://docs.vllm.ai/en/stable/contributing/profiling/)

The attribution artifact belongs beside the paired benchmark result and must
identify source revision and commands. A screenshot without raw export is not
evidence.

## 3. Build a performance ledger

For every major region record:

| Field | Meaning |
|---|---|
| wall share | percentage of measured end-to-end time |
| launch count | launches per generated token and per request |
| bytes | expected and measured global-memory traffic |
| arithmetic | useful operations and tensor-core eligibility |
| limiter | bandwidth, compute, occupancy, launch, or synchronization |
| lower bound | best plausible time if the proposed waste disappears |
| owner | code path and person / issue responsible |

A candidate enters implementation only if its optimistic bound materially moves
the remaining gap. Ten 1% wins do not close a ~4.8× hole.

| Observation | First hypothesis to test |
|---|---|
| low GPU busy, low memory activity | host launch gaps, synchronization, scheduler starvation |
| high GPU busy, high memory activity | traffic, layout, KV / activation movement, bandwidth ceiling |
| high GPU busy, low memory activity | compute efficiency, tiny kernels, occupancy, instruction mix |
| Smid far below baseline on both | batching and device-residency architecture before kernel tuning |

## 4. Optimize exact execution in order

1. Eliminate host round trips and synchronization from the token loop.
2. Keep weights, KV state, activations, logits boundaries, and sampling state on
   device for their full useful lifetime.
3. Reduce launch count through evidence-backed graph fusion and persistent work.
4. Match matrix / vector algorithms to live batch tiers and verify physical
   dispatch, not just policy selection.
5. Revisit layout and weight packing only when the ledger proves traffic or
   transaction shape is limiting.
6. Tune overlap only after dependencies are correct.

Approximation, quantization, and pruning are separate modes. They may not be
used to satisfy an exact-quality claim.

## 5. Use paired gates

Each candidate passes local correctness, component GPU validation, a focused
A/B, then the complete paired protocol. Keep negative results. Promote only
from repeated samples with physical-path telemetry and matched quality.

## Why this method is public

- one paired protocol replaces competing benchmark targets;
- a measured ledger prevents attractive but immaterial experiments;
- explicit kill criteria stop unbounded refinement of a losing hypothesis;
- the same discipline is what library consumers should demand of any
  “specialized” deployment story.
