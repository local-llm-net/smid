# exact-fused-l4-artifact
kind: iteration   agent: codex   ts: 2026-07-28T15:40:08Z
files: [campaigns/l4-bench.yaml:108,dist/smid]

## Change
Built pushed commit ed1a113 as a portable Bullseye release, validated and published it content-addressed, and repinned the H100 campaign. The binary contains exact fused BF16 decode GEMV and tiled prefill epilogues while the compatible schema-v10 Qwen2.5 model object remains reused because runtime JIT emits current kernels from its IR.

## Verify
- Portable binary: 32,125,864 bytes; SHA-256 c1e8cadd7be176c17f19b8ee58e383730d059a63593c6e537096e6a8d079e7c2; stripped x86-64 ELF; maximum GLIBC requirement 2.30; smid 0.1.0.
- Binary object: artifacts/smid-binary/3a/3a559b85c8414db9bf20deb0a8c2d58cc555e053b2142a7e85257d82c2eb0b50; repeat upload returned already-present with the exact byte size.
- The artifact passed local CPU-fallback L1 28/28 and L2 14/14; exact generated fused CUDA and the complete workspace gate passed before release build.
- Offline dry-run retains exactly two on-demand H100 jobs and unchanged quality/performance gates with $10/job and $20/session ceilings.
- Read-only preflight found both objects, zero active or smid-labelled Vast instances, zero volumes, and five compatible H100 SXM offers. Cheapest was $2.2696/hour at offer 41819339, projecting $4.54 for two full-wall jobs under the hard $20 ceiling.
- No instance or volume was provisioned; cloud compute spend was $0. Production fusion flags remain off until strict live L1 numerical validation.

## Next
Exact revision ed1a113 is ready for a separately approved strict GPU L1 validation of fused SiLU/Bias at decode and prefill shapes. Continue no-spend performance auditing meanwhile.
