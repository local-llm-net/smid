# adversarial-softmax-artifact
kind: iteration   agent: codex   ts: 2026-07-26T23:38:00Z
git_sha: 7fbe281
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build the clean 19-case release with adversarial Softmax coverage, verify its
nine-case five-tag selection, upload the 41,469,520-byte binary, and pin L1 to:
`artifacts/smid-binary/62/62c84c3d9cd3d7909b24e31132d679a3c110ff2563a2812abfadf16b8f7876ed`.

## Why

The immediately prior artifact contained the runtime/codegen fixes but not the
new all-negative, rows-greater-than-width hardware verifier. This pin makes the
strict GPU campaign capable of proving both Softmax corrections.

## Verify

- Release five-tag filter selected nine cases; all passed locally through the
  no-CUDA fallback.
- Read-only storage/Vast preflight passed against the exact artifact.
- Five compatible bid/spot offers were available; cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01; hard selected-plan ceiling is $0.20.
- Account inventory showed zero active and zero smid-labelled instances.
- No instance was provisioned and no persistent volume was configured.

## Next

After fresh operator approval, run the exact five-tag L1 campaign under its
$0.20 selected-plan ceiling. Monitor it to terminal state, verify cleanup,
record actual spend, and replay/fix any captured CUDA mismatch offline.
