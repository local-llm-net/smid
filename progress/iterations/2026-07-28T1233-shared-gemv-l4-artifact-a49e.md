# shared-gemv-l4-artifact
kind: iteration   agent: codex   ts: 2026-07-28T12:33:58Z
git_sha: 54b3313
files: [campaigns/l4-bench.yaml:108,dist/smid]

## Change
Built the pushed shared-activation BF16 GEMV revision as a portable Bullseye release, published it content-addressed, and repinned the L4 campaign. Reused the compatible real Qwen2.5 schema-v10 model object because runtime JIT emits the new kernel from its IR.

## Verify
- Portable binary: 32,111,528 bytes; SHA-256 `9c1ec349f06818a5ca7ba48e370fbc310d195006512a31b080f375332639542a`; stripped x86-64 ELF; maximum GLIBC requirement 2.30; `smid 0.1.0`.
- Binary object: `artifacts/smid-binary/68/68a5df465fb935f742f254e355ad1769b295caf8814eadbf14f9d95ef7fcffcf`; repeat upload returned already-present with the exact byte size.
- The artifact itself passed local L1 24/24 and L2 14/14 through CPU fallback on this non-GPU host. The exact shared-GEMV CUDA source separately compiled under CUDA 12.6.
- Offline dry-run plans exactly two on-demand H100 jobs with the unchanged hard gates and $10/job, $20/session ceilings.
- Read-only preflight found both objects, zero active Vast instances, zero smid-labelled instances, zero account volumes, and two compatible H100 SXM offers. The cheapest one-GPU offer was $3.6489/hour (offer 34211765), projecting $7.30 for two full-wall jobs under the hard $20 ceiling.
- No instance or volume was provisioned; cloud compute spend was $0. Remote storage added only the 32 MB immutable binary. The existing 15.24 GB model object was not duplicated. Local release cache, schema-v10 Qwen build, source checkpoint, and portable binary remain retained; disposable dev output had been reclaimed.

## Next
Paid L4 still requires fresh explicit approval. Continue the no-spend performance audit from pushed commit 54b3313; use this exact binary/model pair for any future approved silicon measurement.
