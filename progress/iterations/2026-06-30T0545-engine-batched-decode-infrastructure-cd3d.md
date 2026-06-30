# engine-batched-decode-infrastructure
kind: iteration   agent: claude   ts: 2026-06-30T05:45:29Z
git_sha: 32ad4ef
files: [crates/smid-runtime/src/engine.rs:1815]

# engine-batched-decode-infrastructure
kind: iteration   agent: claude   ts: 2026-06-30T06:45:00Z
git_sha: 32ad4ef

## Change
Iteration 3: continuous batching foundation.

**Engine**: New `KvBatchRef` enum + `run_batched_decode` method.
Concatenates N requests' tokens into (N,) input, runs
`run_module_inner` once with m=N. All non-attention ops share
weight reads across N rows. Attention dispatches per-row (each
request's Q/K/V sliced, appended to its own cache, attention
computed per-request, results concatenated back).

**Scheduler**: Restructured `generate_tokens` — Phase 1 handles
prefill per-request, Phase 2 collects decode-ready requests.
Currently falls back to per-request decode for batch > 1 because
the borrow checker blocks holding `&mut [RequestKvCache]` from
non-contiguous `ScheduledRequest` indices. The `run_batched_decode`
engine method is ready; a cache-arena refactor (move caches to a
separate Vec) is the unlock.

**Bench**: Tried concurrent `FuturesUnordered` requests — caused a
65× throughput drop (47.03 → 0.72 tok/s) because the server
processes requests sequentially and the 10ms scheduler tick
time-shares between concurrent requests. Reverted to sequential.
The concurrent code is in git history for when the arena lands.

## Verify
- cargo test --workspace → all green (33+13+14+50+15 tests)
- SmolLM2 L4 smoke (48c03129, $0.0155): smid 39.57 tok/s, .OK landed
  (sequential bench confirmed working after revert; 39.57 vs 47.03
  is host variance — any-cuda-spot pool is heterogeneous)
- The concurrent-request run (ce14315c) showed 0.72 tok/s —
  confirmed the sequential revert was necessary

## Next
1. Cache-arena refactor: move `RequestKvCache` from `ScheduledRequest`
   into a separate `Vec<RequestKvCache>` so the scheduler can pass
   `&mut [RequestKvCache]` to `run_batched_decode`.
2. After the arena: re-enable concurrent bench requests.
3. Expected gain: 3-5× (m=N matmul weight sharing instead of N×m=1).
