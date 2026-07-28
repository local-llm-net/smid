# warp-gemv-l4-artifact
kind: iteration   agent: codex   ts: 2026-07-28T11:54:04Z
git_sha: 3a41d3a
files: [campaigns/l4-bench.yaml:108,dist/smid]

## Change
Built the pushed BF16 warp-GEMV revision as a portable Bullseye release, published it to immutable storage, and repinned the L4 campaign. Reused the existing real Qwen2.5 schema-v10 model object: the runtime JIT consumes its IR and emits kernels from the current binary, so recompiling and uploading an identical 15.24 GB archive would waste local and remote storage.

## Verify
- Portable binary: 32,111,528 bytes; SHA-256 `69f4ab40299f0d3b7f9067524bfbc53591eee50608a22952e48eb2aad8f2a90d`; stripped x86-64 ELF; maximum GLIBC requirement 2.30; `smid 0.1.0`.
- Binary object: `artifacts/smid-binary/dc/dcf190ea1bd197121f4628d7c4a4bd4efc1a6e7e379a038866912f7372e71361`. A repeat upload returned already-present with the exact 32,111,528-byte size.
- The artifact itself passed local L1 24/24 and L2 14/14 through CPU fallback on this non-GPU host. The kernel checkpoint separately compiled its exact BF16 GEMV+WMMA source under CUDA 12.6.
- `docker buildx build --check` completed with no Dockerfile warnings.
- Offline dry-run still plans exactly two on-demand H100 jobs, each capped at $10 and the session capped at $20, with chat-mixed speedup >=1.7, long-context speedup >=2.0, MMLU >=50, and quality drop <=0.1.
- Read-only preflight found both exact objects, zero active Vast instances, zero smid-labelled instances, zero account volumes, and three compatible on-demand H100 SXM offers. The cheapest available offer had two GPUs at $4.4015/hour (offer 27383708), giving an $8.80 two-job full-wall projection under the hard $20 ceiling.
- No instance or volume was provisioned; cloud compute spend was $0. Remote storage added only the 32 MB content-addressed binary. The current Qwen build, retained source checkpoint, 2.7 GB release cache, and portable binary remain local; disposable dev/test output had already been reclaimed.

## Next
Paid L4 still requires a fresh explicit approval. Until then, continue the no-spend execution-path and model-family audit from pushed commit 3a41d3a; use this exact binary/model pair for any future approved measurement.
