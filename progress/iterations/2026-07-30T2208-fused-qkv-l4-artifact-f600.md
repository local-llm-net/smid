# fused-qkv-l4-artifact
kind: iteration   agent: codex   ts: 2026-07-30T22:08:29Z
files: [campaigns/l4-bench.yaml:109,dist/smid]

## Change

Built pushed commit 1415b0b as a portable Bullseye release, validated and published it content-addressed, and repinned the H100 campaign. The binary carries the exact shared-Q/K/V multi-output dispatch in addition to the existing BF16 GEMV, tiled prefill, gated-MLP, learned-bias, and residual epilogue paths. The compatible schema-v10 Qwen model remains reused; because it has learned Q/K/V biases it exercises the existing MatMul-to-Bias fusion rather than falsely claiming the unbiased parallel-QKV path.

## Verify

- Portable binary: 32,171,080 bytes; SHA-256 4e45fb58acad7695d30ea3567971d68f223742dc0c269a96a11801cd7c953969; stripped x86-64 ELF; maximum GLIBC requirement 2.30; smid 0.1.0.
- Binary object: artifacts/smid-binary/06/064c50020f381dbabe24758424caad1f771154a27a075c65814df283f084ff36; repeat upload returned already-present with the exact byte size.
- The artifact passed local CPU-fallback L1 34/34 and L2 14/14. Exact generated Q/K/V CUDA source compiled under CUDA 12.6 and the full workspace gate passed before release build.
- Offline dry-run retains two on-demand H100 jobs, unchanged quality/performance gates, and $10/job plus $20/session ceilings.
- Read-only preflight found both artifacts, zero smid-labelled Vast instances, no configured or account volumes, and five compatible H100 SXM offers. One unrelated active account instance was left untouched. Cheapest was $2.2015/hour at offer 28160508, projecting $4.40 under the $20 ceiling.
- No instance or volume was provisioned; cloud compute spend was $0. Production fusion flags remain off pending strict live validation.

## Next

Push the artifact-pin commit, then audit and implement the next full-block megakernel gap. Paid GPU validation remains separately gated.
