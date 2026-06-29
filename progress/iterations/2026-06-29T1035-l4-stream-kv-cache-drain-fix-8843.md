# l4-stream-kv-cache-drain-fix
kind: iteration   agent: claude   ts: 2026-06-29T10:35:33Z
git_sha: HEAD
files: [crates/smid-runtime/src/server.rs:345,crates/smid-runtime/src/scheduler.rs:530]

## Change
Fixed the 4.5x VRAM over-allocation root cause: `stream_response` (the
SSE/streaming HTTP handler) used to take `_id: u64` and never call
`take_finished(_id)`. The blocking twin `blocking_response` does call it
(server.rs:240), so blocking requests released their per-request
`DeviceKvCache` cleanly — but every streaming request parked forever in
`self.finished` holding its `ScheduledRequest` (and the embedded
`RequestKvCache.device: Option<DeviceKvCache>` with all per-layer K+V
`Arc<CudaSlice>`). New `StreamDrainGuard` RAII wrapper guarantees
`take_finished` fires on BOTH the normal-completion path (awaited
`drain_now` before the SSE `[DONE]`) AND the early-disconnect path
(fire-and-forget `tokio::spawn` in `Drop`, idempotent via an
`AtomicBool`). Also added `Scheduler::finished_count()` for
introspection + tests.

## Why
L4 run 6ebcf563 (2026-06-28) reported "Process(smid) has 67.57 GiB in
use" for a 7B / ~15 GiB-of-weights model. Path-(b) subprocess-spawn fix
got us the same-SKU sequential measurement shape, but it only papers
over the leak — the actual GPU budget remained ~4.5x model size. For
Qwen2.5-7B-Instruct at 32K context, each streaming request holds:
  28 layers × (K + V) × 32K rows × 512 elems × 4 B = ~3.75 GiB
For 14 prompts (the L4 `chat-mixed` workload) × 1 measured run = 14
streaming requests, that's 14 × 3.75 GiB ≈ 52 GiB leaked on top of the
~16.5 GiB bf16 device weights → 68 GiB observed, matching the run.
Previously the scheduler.rs:283 parking step (`self.finished.insert(...)`)
had NO matching drainer for streaming — `blocking_response` was the
only caller of `take_finished`. Found via grep that `_id: u64` was
unused in the streaming handler signature.

## Verify
- `cargo test -p smid-runtime` → 33/33 passed (1 new:
  `scheduler::tests::finished_count_tracks_drained_requests` asserts
  the enqueue→step→finish→drain lifecycle and the idempotency of
  double `take_finished`).
- `cargo test -p smid-cli` → 13/13 passed (subprocess tests from the
  previous iteration still pass; the StreamDrainGuard doesn't affect
  that path).
- `cargo test --workspace --no-fail-fast -- --skip
  run_cpu_generates_dose_response` → 361/361 passed across all
  packages. Skipped one pre-existing test (tries to `docker run`
  llama.cpp-cpu locally; unrelated to this change).
- `cargo build --workspace` clean (only pre-existing warnings).
- 0 GPU spend. No L4 re-run attempted (bright line #4 — release-gate).

## Next
1. Operator: rebuild the smid binary, upload via
   `smid storage upload-binary`, update `l4-bench-diag.yaml`'s
   `smid_binary_key`. No source change to the campaign itself needed.
2. Operator: re-run `smid orchestrate --campaign
   campaigns/l4-bench-diag.yaml --confirm-spend` (single job,
   ~$0.65-1.00). Expected post-fix: smid holds ~16.5 GiB (bf16
   weights) + ~3.75 GiB (one in-flight request's kv_cache) ≈ ~20 GiB
   — vLLM then has 60 GiB headroom on the 80 GiB H100, well above
   its ~15-30 GiB load requirement → vLLM loads, serves, and the
   combined report assembles with both rows.
3. If the L4 `.OK` lands: this iteration + the previous path-(b)
   subprocess-spawn iteration are both in. The remaining Phase-1 work
   is the SGLang re-add (deferred; outlines packaging), then the
   headline-vs-vLLM analysis write-up for the Phase-1 exit gate.
