# fused-residual-l4-artifact
kind: iteration   agent: codex   ts: 2026-07-29T07:52:05Z
git_sha: 10ab9a8
files: [campaigns/l4-bench.yaml:108,dist/smid]

## Change

Built pushed commit 10ab9a8 as a portable Bullseye release, validated and published it content-addressed, and repinned the H100 campaign. The binary carries exact two-input residual Add epilogues for attention and MLP projections alongside the existing gate and up-Mul fusion paths.

## Verify

- Portable binary: 32,138,024 bytes; SHA-256 4d15019cb57d3539a3ebe2054a07972673b40eb2a3104ad7e7157815ab72914a; stripped x86-64 ELF; maximum GLIBC requirement 2.30; smid 0.1.0.
- Binary object: artifacts/smid-binary/71/71a5908dc35eb35526aa910b3a44b9483f6cde3f6f7bbd52c8e9939997d3b141; repeat upload returned already-present with the exact byte size.
- The artifact passed local CPU-fallback L1 32/32 and L2 14/14. Exact generated residual-fusion CUDA source and the full workspace gate passed before release build.
- Offline dry-run retains two on-demand H100 jobs, unchanged acceptance gates, and $10/job plus $20/session ceilings.
- Read-only preflight found both artifacts, zero smid-labelled Vast instances, no configured or account volumes, and three compatible H100 SXM offers. One unrelated active account instance was left untouched. Cheapest was $3.6822/hour at offer 34211769, projecting $7.36 under the $20 ceiling.
- No instance or volume was provisioned; cloud compute spend was $0. Production fusion flags remain off pending strict live validation.

## Next

Continue local feature/performance auditing from pushed and preflight-ready revision 10ab9a8. Paid GPU validation remains separately gated.
