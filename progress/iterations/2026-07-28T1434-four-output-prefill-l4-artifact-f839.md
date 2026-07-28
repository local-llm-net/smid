# four-output-prefill-l4-artifact
kind: iteration   agent: codex   ts: 2026-07-28T14:34:57Z
files: [campaigns/l4-bench.yaml:108,dist/smid]

## Change
Built pushed commit 7b778f0 as a portable Bullseye release, validated and published it content-addressed, and repinned the H100 campaign to the four-output exact-quality prefill kernel. Reused the compatible schema-v10 Qwen2.5 model because runtime JIT emits the current 32x32-output tiled GEMM and shared-activation GEMV from its IR.

## Verify
- Portable binary: 32,111,528 bytes; SHA-256 970a84b427eb37d2407f59f15877ff464951ba9b860dd1b44bc38a98dd2f063b; stripped x86-64 ELF; maximum GLIBC requirement 2.30; smid 0.1.0.
- Binary object: artifacts/smid-binary/96/96b2b12ae4a9bda57b5e040eb8557885adf0d12f098121a805cd1c6d69e201c9; repeat upload returned already-present with the exact byte size.
- The artifact passed local L1 24/24 and L2 14/14 through CPU fallback; exact generated CUDA compilation and the complete workspace gate passed before the release build.
- Offline dry-run retains exactly two on-demand H100 jobs and unchanged quality/performance gates with $10/job and $20/session ceilings.
- Read-only preflight found both objects, zero active Vast instances, zero smid-labelled instances, zero account volumes, and three compatible H100 SXM offers. Cheapest was $2.6732/hour at offer 41555529, projecting $5.35 for two full-wall jobs under the hard $20 ceiling.
- No instance or volume was provisioned; cloud compute spend was $0. Remote storage added only the 32 MB immutable binary and did not duplicate the 15.24 GB model.

## Next
Paid L4 still requires a fresh explicit approval. The exact revision 7b778f0 binary/model pair is ready for live numerical and throughput measurement; continue no-spend audits meanwhile.
