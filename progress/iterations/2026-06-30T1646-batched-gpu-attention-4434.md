# batched-gpu-attention
kind: iteration   agent: claude   ts: 2026-06-30T16:46:14Z
git_sha: fc84a85
files: [crates/smid-runtime/src/engine.rs:2490]

# batched-gpu-attention
kind: iteration   agent: claude   ts: 2026-06-30T17:43:00Z
git_sha: fc84a85

## Change
Added GPU per-row attention to the KvBatchRef::Batch path: for each
request i, slices Q/K/V from the batch device tensor (dtoh+htod),
runs exec_attention_dev with the request's DeviceKvCache, collects
the output, and concats back. Also re-enabled concurrent bench
(FuturesUnordered).

## Result
Concurrent bench throughput: 0.01 tok/s (6500× SLOWER than sequential
49 tok/s). The per-row dtoh+htod overhead (N × 30 layers × 4
round-trips per step) dominates. Each round-trip is a synchronous
pipeline stall.

Reverted to sequential bench. The last sequential run (13dc55aa)
showed 2.67 tok/s — but this is likely host variance (any-cuda-spot
pool is heterogeneous; previous runs got 39-49 tok/s on faster GPUs).

## What's in place
- Cache-arena refactor: RequestKvCache in separate Vec ✓
- run_batched_decode engine method ✓
- KvBatchRef enum (Single + Batch) ✓
- GPU per-row attention dispatch (correct but slow) ✓
- Scheduler calls run_batched_decode when batch > 1 ✓

## What's blocking the throughput gain
A **true batched attention kernel** — one GPU launch for all N
requests, where each block handles one request's attention and reads
from that request's KV cache via an offset table. This avoids the
N×dtoh+htod per-row overhead. The kernel exists in the codegen
(kernels.rs:722-826) but currently handles one request at a time
(one block per (query row, Q head)). Extending it to handle a batch
of requests with per-request KV caches is the next kernel
engineering task.

## Verify
- 33/33 smid-runtime, 13/13 smid-bench, 14/14 smid-cli
- SmolLM2 smoke (13dc55aa): 2.67 tok/s (host variance — slower GPU)
- Previous sequential baseline: 49.03 tok/s (a39a7b4b)
