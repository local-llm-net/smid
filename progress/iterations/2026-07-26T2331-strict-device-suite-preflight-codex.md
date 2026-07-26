# strict-device-suite-preflight
kind: iteration   agent: codex   ts: 2026-07-26T23:31:00Z
git_sha: 478ee02
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build the clean strict-device release, verify all six selected attention,
reduce, bf16-weight, and WMMA cases, upload its 41,451,832-byte binary, and pin
L1 to:
`artifacts/smid-binary/ae/ae5e61519515f74336179604b7260a43b4b7a59d22b7228248c714c7317e3f49`.

## Why

The prior artifact did not contain real paid-suite bf16 cases. This immutable
release makes one cheap CUDA job capable of validating geometric K/V growth,
device argmax, typed bf16 weights, and the WMMA dispatch symbol under strict
fail-closed checks.

## Verify

- Release four-tag filter selected six cases; all passed locally.
- Read-only storage/Vast preflight passed against the exact artifact.
- Five compatible bid/spot offers were available; cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01; hard selected-plan ceiling is $0.20.
- Account inventory showed zero active and zero smid-labelled instances.
- No instance was provisioned and no persistent volume was configured.

## Next

After fresh operator approval, run the exact four-tag L1 campaign under its
$0.20 ceiling. Monitor it to terminal state, verify cleanup, record actual
spend, and immediately replay/fix any captured CUDA mismatch offline.
