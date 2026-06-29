# l4-bench-out-of-process-serve
kind: iteration   agent: claude   ts: 2026-06-29T10:26:38Z
git_sha: HEAD
files: [crates/smid-cli/src/main.rs:2749]

## Change
`cmd_bench` now spawns `smid serve` as a CHILD PROCESS via
`spawn_smid_serve_subprocess` (tokio::process::Command + kill_on_drop=true),
not as an in-process tokio task. Stdout/stderr go to
`/tmp/smid-bench-serve.{stdout,stderr}.log` (sibling of the existing
per-baseline logs). After measurement we `start_kill()` (SIGKILL, not
SIGTERM) the child and `wait().await` it, then sleep 5s for the CUDA driver
to reclaim the context. Also dropped the in-process archive/bytes from
`cmd_bench` — only the model name is read; the 15 GB+ .smid is mmap'd by the
child, not loaded into the bench process.

## Why
L4 run 6ebcf563 (2026-06-28) showed smid holding 67.57 GiB VRAM for a 7B
model after `server_handle.abort()`. The 4.5x over-allocation is a real
runtime bug, but the IMMEDIATE blocker on the L4 path is that an in-process
abort CANNOT release VRAM: the spawned scheduler task in
`smid_runtime::server::serve` (server.rs:128-138) holds an `Arc<Engine>`
→ `CudaDevice` that's never dropped, and `CudaDevice` is process-global —
only the OS releases it on process exit. Mirrors the onstart pattern
(main.rs:1044 — `nohup /usr/local/bin/smid serve ...`); that L3/L4
sibling has always been out-of-process, only the bench subcommand was
in-process.

## Verify
- `cargo test -p smid-cli` → 13 passed (incl. 2 new
  `bench_subprocess_tests`): kill+reap contract + `kill_on_drop` safety
  net. Reaper time <10s in tests; in production expect <2s on H100.
- `cargo test -p smid-runtime` → 32 passed (no engine change).
- `cargo test -p smid-bench --lib -- --skip run_cpu_generates_dose_response`
  → 13 passed (the skipped test hangs on a pre-existing docker-launch path,
  not on this change; reproduced on commit 0e738a9 before the diff).
- `cargo test -p smid-component-tests -p smid-orchestrate -p smid-storage
  -p smid-analysis -p smid-selection -p smid-ingest -p smid-cache
  -p smid-dispatcher -p smid-eval -p vastai-client` → all green
  (~186 tests across the auxiliaries).
- `cargo build -p smid-cli -p smid-bench` clean; only pre-existing
  warnings (line 2516, 2630 mut-hints, harness doc warnings).
- 0 GPU spend. No L4 re-run attempted (bright line #4 — release-gate).

## Next
1. Operator: rebuild + reupload the smid binary (new blake3 → new
   `smid_binary_key`); the l4-bench-diag campaign points at a fixed key.
2. Operator: re-run `smid orchestrate --campaign campaigns/l4-bench-diag.yaml
   --confirm-spend` (single job, ~$0.65-1.00). Expected: smid measured clean,
   child SIGKILLed, vLLM spawned on a smid-free card → one `.OK` with both
   rows.
3. If the L4 `.OK` lands: open a follow-up iteration to investigate the
   67 GiB / 4.5x over-allocation itself (path (a) — engine/runtime work:
   drop host `weights` map after upload, audit device_activations retention,
   bound the KV-cache pre-allocation by actual workload context). That's
   its own L1 validation pass, not a release-gate.
