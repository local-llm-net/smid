# metadata-reuse-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T08:46:00Z
git_sha: c1be5c9
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build the clean reusable-metadata release, verify its ten-case five-tag
selection, upload the 41,582,312-byte binary, and pin L1 to:
`artifacts/smid-binary/cc/ccd3339e0084c737a46becfa533cf58950b6d563fea78776996c92b4bc909460`.

## Why

This artifact carries the strict one-allocation contract for multi-step
batched decode. The immediately prior pin still allocated a packed metadata
slice in every attention layer and token.

## Verify

- Release five-tag filter selected ten cases; all passed locally through the
  no-CUDA fallback.
- Offline campaign planning produced exactly one L1 job.
- Read-only storage/Vast preflight passed against the exact artifact.
- Five compatible bid/spot offers were available; cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01; hard selected-plan ceiling is $0.20.
- Account inventory showed one unrelated active instance and zero
  smid-labelled instances.
- No instance was provisioned and no persistent volume was configured.

## Next

After fresh operator approval, run the exact five-tag L1 campaign under its
$0.20 selected-plan ceiling. Monitor to terminal state, verify cleanup, and
use its strict CUDA result before claiming asynchronous metadata reuse is
hardware-validated.
