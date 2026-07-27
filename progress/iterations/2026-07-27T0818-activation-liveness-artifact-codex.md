# activation-liveness-artifact
kind: iteration   agent: codex   ts: 2026-07-27T08:18:00Z
git_sha: 55a1ad8
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build the clean activation-liveness release, verify its nine-case five-tag
selection, upload the 41,484,984-byte binary, and pin L1 to:
`artifacts/smid-binary/a5/a54042d0a65b9c2e72dfc02a157d297874431cde0e17fae1f6bc6c9d1ce70d1f`.

## Why

The preceding artifact retained every intermediate for the whole pass. This
immutable release contains last-consumer reclamation and can validate its
interaction with attention, reductions, bf16 paths, fused WMMA, and adversarial
Softmax under strict device execution.

## Verify

- Release five-tag filter selected nine cases; all passed locally through the
  no-CUDA fallback.
- Read-only storage/Vast preflight passed against the exact artifact.
- Five compatible bid/spot offers were available; cheapest was $0.0313/hour.
- Projected full-wall spend was $0.01; hard selected-plan ceiling is $0.20.
- Account inventory showed zero active and zero smid-labelled instances.
- No instance was provisioned and no persistent volume was configured.

## Next

After fresh operator approval, run the exact five-tag L1 campaign under its
$0.20 selected-plan ceiling. Meanwhile audit repeated batched-attention
metadata uploads and preserve request/cache isolation in any optimization.
