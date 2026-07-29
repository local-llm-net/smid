# fused-up-mul-l4-artifact
kind: iteration   agent: codex   ts: 2026-07-29T00:13:08Z
git_sha: 7c94913
files: [campaigns/l4-bench.yaml:108,dist/smid]

## Change

Built pushed commit 7c94913 as a portable Bullseye release, validated and published it content-addressed, and repinned the H100 campaign. The binary contains the executable exact BF16 up-projection-to-Mul epilogue in addition to the existing gate activation fusion.

## Verify

- Portable binary: 32,134,024 bytes; SHA-256 f5bc3938afdfc2506f60fab260f4e6d516b450dfd9edd6edee3eb452d2013874; stripped x86-64 ELF; maximum GLIBC requirement 2.30; smid 0.1.0.
- Binary object: artifacts/smid-binary/73/7393d0fac2655c10947f923aa18008e79568d52ed5f431e10c54045a735eff06; repeat upload returned already-present with the exact byte size.
- The artifact passed local CPU-fallback L1 30/30 and L2 14/14. Exact generated two-input CUDA source and the complete workspace gate passed before the release build.
- Offline dry-run retains two on-demand H100 jobs and unchanged quality/performance gates with $10/job and $20/session ceilings.
- Read-only preflight found both artifacts, zero smid-labelled Vast instances, no configured or account volumes, and four compatible H100 SXM offers. One unrelated active account instance was left untouched. Cheapest was $2.4027/hour at offer 34930660, projecting $4.81 under the $20 ceiling.
- No instance or volume was provisioned; cloud compute spend was $0. Production fusion flags remain off until strict live L1 numerical validation.

## Next

Continue the autonomous performance audit from pushed and preflight-ready revision 7c94913. A paid GPU validation remains a separate explicitly approved action.
