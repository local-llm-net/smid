# l4-run13-FIRST-SUCCESS-but-smid-vram-starved-oom
kind: run   agent: dipankar   ts: 2026-06-27T22:10:53Z
run_id: b6e7773a
git_sha: b95d2f4

# L4 · l4-bench-diag · SUCCESS (first clean L4!) — but smid VRAM-starved, number invalid

- run_id: `b6e7773a-38af-4514-833f-8c016ba8020e`
- instance_id: `42908363`
- spend_usd: 0.3581

## Milestone
FIRST L4 SUCCESS after 13 runs / ~$22. The harness ran end-to-end and
produced a real head-to-head table. Infrastructure keystone CLOSED:
smid CUDA engine GPU-resident, vLLM measured, smid measured, report
generated, .OK written.

## The numbers (Qwen2.5-7B / H100 / chat-mixed)
| Stack | TTFT p50 ms | Throughput tok/s | MMLU  | Speedup |
| vllm  |    18.14    |     136.08       | 70.00 |  1.00x  |
| smid  |   811.50    |      10.65       |  0.00 |  0.08x  |

## BUT the smid number is INVALID (not apples-to-apples)
The onstart.log shows `DriverError(CUDA_ERROR_OUT_OF_MEMORY)` on nearly
EVERY smid decode step during its measured run. smid came up GPU-resident
FIRST (the 180s-health fix worked), but once vLLM was also resident (even
at 0.4 util), smid's per-step KV/activation allocations OOM'd. It fell to
a broken per-token fallback emitting token_id=198 (newline) forever →
MMLU 0.00, throughput 10.65 (garbage), 13x SLOWER than vLLM.

So smid ran DEGRADED on a starved GPU vs a healthy vLLM. The 0.08x is an
artifact of the co-residency OOM, NOT smid's real throughput. The VRAM
cap (0.4 vLLM) helped smid COMPILE but not RUN — smid's runtime
allocates more per-step VRAM than the leftover ~48GB headroom under load,
OR there's a per-step allocation leak (it re-allocates every decode step
rather than reusing a KV pool).

## Next (decision)
This is now a smid RUNTIME issue, not a harness/baseline one — and it's
the real Phase-1 thesis question surfacing. Options: (a) measure smid
ALONE (no co-resident baseline) for its true throughput, then compare to
vLLM's separately-measured number; (b) fix smid's per-step VRAM
allocation (KV pool reuse) — engine-API work, ask operator; (c) lower
vLLM util further / raise smid's headroom. Cumulative L4 spend ~$21.9.
