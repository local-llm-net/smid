# no-memset-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-26T23:36:00Z
git_sha: 6123aa0
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build the clean no-output-memset and Softmax-correctness release, verify the
expanded five-tag selection, upload its 41,465,920-byte binary, and pin L1 to:
`artifacts/smid-binary/c9/c9933b5c5b1af46aa2530c623b8dce736ad6109b31a9d48b9ff5c715564cdb6d`.

## Why

The prior artifact predated the removal of redundant device clears and the
Softmax row/max fixes. The refreshed immutable binary lets one strict GPU job
exercise all affected device-output invariants plus the recent K/V, argmax,
bf16, and fused-WMMA paths.

## Verify

- Release five-tag filter selected eight cases; all passed locally through the
  no-CUDA fallback.
- Offline campaign planning passed with one selected L1 job.
- Read-only storage/Vast preflight passed against the exact artifact.
- Five compatible bid/spot offers were available; cheapest was $0.0355/hour.
- Projected full-wall spend was $0.01; hard selected-plan ceiling is $0.20.
- Account inventory showed one unrelated active instance and zero
  smid-labelled instances.
- No instance was provisioned and no persistent volume was configured.

## Next

After fresh operator approval, run the exact five-tag L1 campaign under its
$0.20 selected-plan ceiling. Monitor it to terminal state, verify cleanup,
record actual spend, and replay/fix any captured CUDA mismatch offline.
