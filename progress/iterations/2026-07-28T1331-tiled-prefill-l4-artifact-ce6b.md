# tiled-prefill-l4-artifact
kind: iteration   agent: codex   ts: 2026-07-28T13:31:32Z
files: [campaigns/l4-bench.yaml:108,dist/smid]

## Change
Built pushed commit d1d4032 as a portable Bullseye release, validated the artifact, published it content-addressed, and repinned the H100 L4 campaign. Reused the compatible schema-v10 Qwen2.5 model object because runtime JIT emits both the new exact-quality tiled prefill GEMM and the decode GEMV from stored IR.

## Verify
- Portable binary: 32,111,528 bytes; SHA-256 b52c50bebe4b03a735790ff52c180daf2f2ad5b9112e64ffda48eff032149242; stripped x86-64 ELF; maximum GLIBC requirement 2.30; smid 0.1.0.
- Binary object: artifacts/smid-binary/fc/fc4f116e6cc0594db667040132d04b0fc865d61df77e0e056ef665bb1ceb6d30; repeat upload returned already-present with the exact byte size.
- The artifact itself passed local L1 24/24 and L2 14/14 through CPU fallback on this non-GPU host. The exact generated CUDA source separately compiled under CUDA 12.6.
- Offline dry-run plans exactly two on-demand H100 jobs with unchanged quality/performance gates and $10/job, $20/session ceilings.
- Read-only preflight found both objects, zero smid-labelled instances, zero account volumes, and two compatible H100 SXM offers. One unrelated account instance was active. The cheapest one-GPU offer was $3.6489/hour at offer 34211769, projecting $7.30 for two full-wall jobs under the hard $20 ceiling.
- No instance or volume was provisioned; cloud compute spend was $0. Remote storage added only the 32 MB immutable binary and did not duplicate the retained 15.24 GB model.

## Next
Paid L4 still requires a fresh explicit approval. Continue the no-spend performance audit from pushed commit d1d4032 and use this exact binary/model pair for any future approved silicon measurement.
