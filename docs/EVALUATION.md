# Evaluation contract

Performance claims require a **same-host, paired, quality-gated** measurement.
Microbenchmarks diagnose; they do not publish claims.

This contract is part of Smid’s ecosystem offer: a reusable way to say whether
an exact specialized deployment beat a pinned general baseline — or failed
honestly. Positioning: [ECOSYSTEM](ECOSYSTEM.md).

The historical research target was Smid / vLLM ≥ 1.70 on the protocol below.
That target was **not met** (best retained ≈0.356×). The protocol remains for
reproduction and attribution, not as a product release bar
([STATUS](STATUS.md)).

## Paired protocol

| Field | Value |
|---|---|
| model | pinned `Qwen/Qwen2.5-7B-Instruct` revision and derived bundle |
| target | one NVIDIA L4 24 GB, exact host recorded |
| workload | `throughput-batch-8` |
| candidate | Smid native exact execution |
| baseline | pinned tuned vLLM (campaign image pins the version) |
| primary metric | successful generated tokens / measured batch wall time |
| historical target | Smid / vLLM throughput ≥ 1.70 (**falsified**) |
| quality | identical evaluation inputs and matched exact acceptance score |
| samples | at least three valid paired samples |

Lab entry point (optional packages):

```text
ops/campaigns/l4-splitk8-policy-qwen7b-l4.yaml
cargo run -p xtask -- launch   # dry-run unless spend flags are set
```

## Saturation evidence

The paired campaign requires `nvidia-smi` samples every 100 ms during the
measured passes for both Smid and vLLM. Warm-up, model load, and the MMLU
sentinel are outside the sampling window. Each benchmark row embeds a
`smid.gpu-saturation.v1` object with the GPU UUID, covered wall time, valid and
failed sample counts, GPU-busy p50/p99, memory-controller-active p50/p99,
allocated memory, and board power when the driver exposes them.

These counters are deliberately coarse. GPU busy means that at least one
kernel was executing during the driver's sample interval; it is not tensor-core
occupancy. Memory-controller activity is not achieved HBM bandwidth. A high
GPU-busy value is necessary evidence against host idle gaps, but it is not proof
that the GPU is efficiently saturated. Nsight Systems/Compute exports remain
required for the 90%-attributed performance ledger.

Validate a retained report before using it for optimization decisions:

```bash
cargo run -p xtask -- saturation validate \
  --report .cache/smid/artifacts/<run-id>/benchmark.json
```

The validator fails on a missing stack, duplicate row, unsupported schema,
fewer than ten valid samples, more than 10% failed queries, mismatched stack
identity, a different GPU UUID between the paired stacks, or impossible values.
`--min-gpu-busy-p50 0.90` is available for a specific utilization experiment,
but is not a release gate: a low value is a diagnostic result that should
direct work toward launch, synchronization, or scheduler gaps.

## Fairness rules

- Run both engines on the same allocated host and driver environment.
- Pin model revision, tokenizer assets, runtime versions, source SHA, bundle,
  policy, prompts, concurrency, input/output lengths, and sampling settings.
- Complete model loading and engine warm-up before starting steady-state timing.
- Count only successful requests and their actual generated tokens; partial
  batches fail.
- Record TTFT and request distributions even when throughput is primary.
- Keep baseline tuning legal and realistic; Smid may not win against an
  intentionally untuned vLLM configuration.
- Reject unknown workload/target names and missing evidence instead of using a
  default.
- Record offer/instance identity, cost, timestamps, logs, and failure reason.
- Retain valid measured-window saturation for both engines; never replace
  missing telemetry with an inferred value.

## Stability

Use paired ratios per host, then report median and relative median absolute
deviation. A claim that the historical 1.7× research target is met still needs
three retained pairs and relative MAD ≤ 3%. A preempted, restarted, thermally
abnormal, incomplete, or quality-failing row is retained as failure evidence
but excluded from the performance estimate with a stated reason.

Runtime policy changes additionally require physical dispatch logs proving the
selected implementation actually ran across the intended live-batch tiers.

## Quality

The current small MMLU slice is a regression sentinel, not a comprehensive
quality evaluation. Deterministic logit/token agreement over a pinned prompt
corpus remains the preferred exactness check for deeper studies.
Approximate modes, if introduced, require a separate artifact and declared
maximum quality delta; their numbers never replace the exact row.

## Claim format

Every public number must name model revision, hardware, workload, batch /
concurrency, engine versions, quality result, sample count / dispersion, and a
link or artifact identifier for raw results.

Until evidence changes, the honest statement is: **Smid is slower than vLLM on
this protocol** (best retained ≈0.356×).
