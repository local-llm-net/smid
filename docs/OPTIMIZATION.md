# Optimization methodology

The slow progress was not caused by a shortage of kernel ideas. It was caused
by optimizing small regions before the end-to-end time distribution was known.
Smid now uses an attribution-first loop.

## 1. Freeze the protocol

The pinned model revision, bundle hash, policy hash, L4 host, vLLM version,
workload, request set, token limits, quality check, and acceptance rules must be
identical before and after a candidate. A protocol change starts a new baseline.

## 2. Screen saturation, then attribute end-to-end time

Every paired run first captures the same measured-window GPU-busy and
memory-controller-active counters for Smid and vLLM. This cheaply separates an
idle/launch-bound candidate from one that keeps the device busy, and prevents a
paid profiler run from targeting the wrong workload. Use `cargo xtask
saturation validate --report <benchmark.json>`; missing telemetry fails closed.

The screen does not satisfy the attribution gate. `nvidia-smi` GPU busy is not
SM occupancy, and memory activity is not achieved HBM bandwidth.

Before another optimization batch, assign at least 90% of measured Smid time to
named regions. Capture CPU launch gaps, host/device synchronization, kernel
duration, achieved occupancy, memory throughput, bytes moved, and launch count.
[Nsight Compute's profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
defines the roofline and workload-analysis concepts used here. vLLM's own
[profiling guide](https://docs.vllm.ai/en/stable/contributing/profiling/)
is the reference for measuring the baseline without attributing its warm-up to
steady-state throughput.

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
| owner | code path and person/issue responsible |

A candidate enters implementation only if its optimistic bound materially
changes the 1.7x result. Ten 1% wins do not close a 4.8x gap.

Interpret the saturation screen before choosing the profiler capture:

| Observation | First hypothesis to test |
|---|---|
| low GPU busy, low memory activity | host launch gaps, synchronization, scheduler starvation |
| high GPU busy, high memory activity | traffic, layout, KV/activation movement, bandwidth ceiling |
| high GPU busy, low memory activity | compute efficiency, tiny kernels, occupancy, instruction mix |
| Smid far below vLLM on both | batching and device-residency architecture before kernel tuning |

## 4. Optimize exact execution in order

1. Eliminate host round trips and synchronization from the token loop.
2. Keep weights, KV state, activations, logits boundaries, and sampling state on
   device for their full useful lifetime.
3. Reduce launch count through evidence-backed graph fusion and persistent work.
4. Match matrix/vector algorithms to live batch tiers and verify physical
   dispatch, not just policy selection.
5. Revisit layout and weight packing only when the ledger proves traffic or
   transaction shape is limiting.
6. Tune overlap only after dependencies are correct. TensorRT-LLM's
   [overlap scheduler description](https://nvidia.github.io/TensorRT-LLM/latest/torch/features/overlap_scheduler.html)
   is useful background, not proof that overlap helps Smid.

Approximation, quantization, and pruning are separate product modes. They may
not be used to pass the exact gate.

## 5. Use paired gates

Each candidate passes local correctness, component GPU validation, a focused
A/B, then the complete exact-L4 protocol. Keep negative results. Promote only
from repeated samples with physical-path telemetry and matched quality.

## How this accelerates work

- one north-star campaign replaces competing benchmark targets;
- a measured ledger prevents attractive but immaterial experiments;
- `xtask` removes hand-built provider/HF/storage setup from each iteration;
- persistent HF/tool caches remove repeated downloads and builds;
- explicit kill criteria stop unbounded refinement of a losing hypothesis;
- design-partner discovery runs concurrently with technical work.
