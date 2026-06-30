# cache-arena-refactor
kind: iteration   agent: claude   ts: 2026-06-30T14:34:40Z
git_sha: 40ffe0b
files: [crates/smid-runtime/src/scheduler.rs:142]

# cache-arena-refactor
kind: iteration   agent: claude   ts: 2026-06-30T15:34:00Z
git_sha: 40ffe0b

## Change
Cache-arena refactor: moved `RequestKvCache` out of `ScheduledRequest`
into a separate `Vec<RequestKvCache>` on the `Scheduler` struct. This
lets the scheduler pass `&mut [RequestKvCache]` to `run_batched_decode`
(the borrow checker couldn't produce mutable slices from non-contiguous
struct fields).

The scheduler now calls `run_batched_decode` when batch > 1. The
engine method concatenates N requests' tokens into (N,) input, runs
`run_module_inner` with m=N. All non-attention ops share weight reads
across N rows. Attention dispatches per-row on CPU.

Tried concurrent bench (`FuturesUnordered`): throughput DROPPED to
0.01 tok/s because the batched attention path runs on CPU (per-row
`host_view` + slicing + `run_attention_with_cache` loop), which is
far slower than sequential GPU-assisted per-request attention. The
matmul speedup (m=N weight sharing) is real but the CPU attention
penalty dominates. Reverted to sequential bench.

The cache-arena + `run_batched_decode` infrastructure is correct and
ready for when batched GPU attention lands (a new kernel that handles
per-row KV caches on device).

## Verify
- cargo test: 33/33 smid-runtime, 13/13 smid-bench, 14/14 smid-cli
- SmolLM2 L4 smoke (a39a7b4b, $0.0142): smid 49.03 tok/s, vLLM 269.59,
  .OK landed. Sequential bench confirmed working with the arena.

## Next
1. Batched GPU attention: a new kernel or dispatch that handles
   per-row KV caches on device (not the CPU per-row loop). This is
   the unlock for the 3-5× throughput gain from true continuous
   batching.
2. Iteration 4: tiled GEMV/GEMM kernel with shared memory (the next
   independent optimization that doesn't depend on batching).
