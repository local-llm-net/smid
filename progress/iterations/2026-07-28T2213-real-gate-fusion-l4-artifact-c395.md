# real-gate-fusion-l4-artifact
kind: iteration   agent: codex   ts: 2026-07-28T22:13:08Z
files: [campaigns/l4-bench.yaml:108,dist/smid]

## Change
Built pushed commit 614e0be as a portable Bullseye release, validated and published it content-addressed, and repinned the H100 campaign. The binary carries dense-family gate scheduling that makes exact BF16 MatMul-to-activation fusion reachable in real Llama, Mistral, Qwen, and Gemma graphs.

## Verify
- Portable binary: 32,125,928 bytes; SHA-256 acbd0d3d19debd31772376401be5bc49cf6087f88ed2615f75279765beaba2f7; stripped x86-64 ELF; maximum GLIBC requirement 2.30; smid 0.1.0.
- Binary object: artifacts/smid-binary/6f/6facb63ee38e1de447453e2d19d90ffed4a75e82ca3874eeff02a9fc3db973b3; repeat upload returned already-present with the exact byte size.
- The artifact passed local CPU-fallback L1 28/28 and L2 14/14; exact generated fused CUDA and complete workspace gates passed before release build.
- Offline dry-run retains two on-demand H100 jobs and unchanged quality/performance gates with $10/job and $20/session ceilings.
- Read-only preflight found both objects, zero active or smid-labelled Vast instances, zero volumes, and four compatible H100 SXM offers. Cheapest was $2.2696/hour at offer 41819336, projecting $4.54 under the $20 ceiling.
- No instance or volume was provisioned; cloud compute spend was $0. Production fusion flags remain off until strict live L1 numerical validation.

## Next
Revision 614e0be is ready for separately approved strict GPU validation. Continue auditing the next real-graph launch and memory boundary without paid compute.
