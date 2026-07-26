# device-boundaries-release-preflight
kind: iteration   agent: codex   ts: 2026-07-26T23:29:00Z
git_sha: ab7f228
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build a clean release at `ab7f228`, run the combined attention/reduce slice,
upload the 41,407,432-byte binary to `smid-test`, and pin the campaign to:
`artifacts/smid-binary/70/70772523d029c3cc8925f4a17c083afa76a7ead69d083ed0e7ea8e5bf6a21890`.

## Why

One narrow CUDA job can now validate both new device-memory boundaries: K/V
history preservation through geometric growth and logits reduction without a
full device-to-host vocabulary transfer.

## Verify

- Release L1 filter selected four cases across `kernel:attention` and
  `kernel:reduce`; all passed locally.
- Read-only storage/Vast preflight passed against the exact artifact.
- Five compatible bid/spot offers were available; cheapest was $0.0278/hour.
- Projected full-wall spend rounded to $0.00; hard plan ceiling is $0.20.
- Account inventory showed zero active and zero smid-labelled instances.
- No instance was provisioned and no persistent volume was configured.

## Next

With fresh operator approval, run the exact two-tag L1 campaign under its
$0.20 hard ceiling, monitor it to terminal state, record actual spend, verify
cleanup, and use any captured mismatch for the next offline iteration.
