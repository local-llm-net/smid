# qwen7b-paired-l4-baseline
kind: iteration   agent: root   ts: 2026-08-06T12:00:00Z
files: [crates/smid-runtime/src/scheduler.rs]

## Result

Run `b28a454c-6cbd-4cbc-b20a-4ef709280fdd` produced the first complete,
acceptance-qualified same-host Qwen2.5-7B Smid/vLLM comparison on L4. The
measurement correctly failed the 1.7x release gate while retaining its
structured rows:

| stack | TTFT p50 | throughput | MMLU |
|---|---:|---:|---:|
| vLLM 0.25.1 | 100.72 ms | 17.4315 tok/s | 100.00 |
| Smid | 321.06 ms | 15.9324 tok/s | 100.00 |

Smid/vLLM throughput is `0.913998x`; there was zero measured quality loss.
The run cost $0.1227 and released its Smid worker. The account's other active
instance was not Smid-labelled and remained outside the cleanup boundary.

## Interpretation

- The exact deployed L4 policy enabled packed BF16 GEMV (minimum confidence
  speedup 1.0536x) and indexed terminal-row prefill (1.8842x), while correctly
  retaining split Qwen2 decode because its megakernel measured only 0.2634x.
- The live trace shows approximately 59-60 ms steady decode steps, close to
  vLLM's aggregate 57.4 ms/token, but a 3.19x TTFT gap. Prefill is the first
  optimization lane; BF16 weight traffic remains the limit for the larger
  headline throughput target.
- Production INFO logging emitted one formatted line per decoded token inside
  the scheduler hot loop. This change moves token IDs to TRACE while retaining
  request admission, completion, and error logs at operator-visible levels.

## Next

Validate the logging removal locally, then batch the next GPU learning run to
measure both chat-mixed and prefill-heavy workloads from one exact artifact.
Use that attribution before changing the exact-prefill tile or weight format.
