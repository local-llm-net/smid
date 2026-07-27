# batched-kv-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T08:36:00Z
git_sha: 26e5d24
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build the clean single-launch batched-K/V release, verify its ten-case
five-tag selection, upload the 41,549,984-byte binary, and pin L1 to:
`artifacts/smid-binary/05/05b6cb5cabd2a269f5d0c8fb4543ed05e633de11339504f4f6960f30e97d5f35`.

## Why

The previous campaign artifact predated both packed batched-attention metadata
and the one-launch multi-request K/V writer. This immutable release also adds
the strict three-request, multi-step GQA case that proves those helpers launch
and keep every request's history isolated.

## Verify

- Release five-tag filter selected ten cases; all passed locally through the
  no-CUDA fallback.
- Offline campaign planning produced exactly one L1 job.
- Read-only storage/Vast preflight passed against the exact artifact.
- Five compatible bid/spot offers were available; cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01; hard selected-plan ceiling is $0.20.
- Account inventory showed zero active and zero smid-labelled instances.
- No instance was provisioned and no persistent volume was configured.

## Next

After fresh operator approval, run the exact five-tag L1 campaign under its
$0.20 selected-plan ceiling. Monitor to terminal state, verify cleanup, record
actual spend, and use any strict CUDA capture to drive the next offline fix.
