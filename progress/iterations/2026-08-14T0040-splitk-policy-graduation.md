# Split-K batch-8 policy graduation

The deterministic split-K WMMA projection is now a policy-addressable product
path rather than an environment-only experiment. L4 batch 8 selects factor 8
only when an immutable runtime policy contains an evidence-derived `enable`;
legacy policies and unlisted batch sizes remain on the single-pass baseline.

## Factor evidence

| factor | Smid throughput samples (tok/s) | median | relative MAD | median TTFT |
|---:|---|---:|---:|---:|
| 4 | 35.82, 35.89, 35.93 | 35.89 | 0.13% | 1,195.36 ms |
| 8 | 35.87, 36.09, 36.19 | 36.09 | 0.28% | 1,196.15 ms |

Factor 8 improves median throughput by 0.56% over factor 4, with effectively
neutral median TTFT (+0.07%). Against retained single-pass run `5477afb3`
(33.54 tok/s), factor 8 is 1.0761x faster. All six finalist rows achieved
MMLU 100 and every candidate run used a physically logged split-K launch.

The promotion input is three distinct factor-8 runs: `750386cc`, `34aef56a`,
and `692b982e`. The reproducible `telemetry promote-split-k` command validates
their telemetry, tags, GPU/workload identity, physical launch logs, quality,
sample uniqueness, relative MAD, and the policy's 1.03x speedup gate before
writing the extended policy.

## Operational learnings

- Native `repetitions` gives every campaign cell a stable sample index and a
  distinct dedup identity; sample zero keeps the legacy hash.
- A successful cached sample is a passing campaign result, not a failure.
- Spot offer `45699409` preempted the second factor-8 sample and is persisted
  in that campaign's exclusion list. The retry deduplicated sample one for
  $0 and paid only $0.0761 for the missing row.
- The four valid repeat rows cost $0.4347; the preempted host cost $0.0550.
