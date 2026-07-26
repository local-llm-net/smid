# bf16-fused-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-26T23:33:00Z
git_sha: a3c886d
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build the clean bf16-fused-WMMA release, verify its two-case tensor-core
selection, upload the 41,463,944-byte binary, and pin L1 to:
`artifacts/smid-binary/25/2518f44dac2d94caac632ef6a0cf4a11cb6ddf4383fbb7fde110f3a7459bf1bf`.

## Why

The previous immutable release predated the fused bf16 WMMA epilogue and its
strict launch counters. Pinning the exact new bytes makes the next CUDA job
capable of failing closed unless both the standalone and fused tensor-core
paths actually dispatch.

## Verify

- Release `kernel:matmul-tensorcore` filter selected two cases; both passed
  locally through the no-CUDA fallback.
- Offline four-tag campaign planning passed with one selected L1 job.
- Read-only storage/Vast preflight passed against the exact artifact.
- Five compatible bid/spot offers were available; cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01; hard selected-plan ceiling is $0.20.
- Account inventory showed one unrelated active instance and zero
  smid-labelled instances.
- No instance was provisioned and no persistent volume was configured.

## Next

After fresh operator approval, run the exact four-tag L1 campaign under its
$0.20 selected-plan ceiling. Monitor it to terminal state, verify cleanup,
record actual spend, and replay/fix any captured CUDA mismatch offline.
