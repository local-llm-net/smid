# gemma3-schema-v10-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T21:59:37Z
git_sha: f8c6f6d
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build the 42,211,416-byte schema-v10 release containing Gemma 3 text and
linear RoPE support, upload it content-addressed to:
`artifacts/smid-binary/6c/6c230444f21104f1fb8e29201b50d1527cd4777c3ab9b8d09dd6885600a0c3bd`,
and pin L1 to that exact object.

## Verify

- Complete local component suite selected 23 cases and passed all 23 in CPU
  fallback mode.
- This host has no `nvcc` or NVIDIA device, so the result is not strict CUDA
  validation.
- L1 dry-run parsed one spot job under the campaign ceilings.
- Read-only preflight found the exact artifact in bucket `smid-test`.
- Vast reported zero active instances and zero account volumes.
- Five compatible spot offers were available; cheapest was $0.0302/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance or persistent volume was provisioned.

## Next

With fresh explicit approval, strict CUDA L1 can exercise schema-v10 linear
RoPE. Continue locally with real lightweight checkpoint validation or the next
major dense-family/runtime gap.
