# qwen3-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T21:47:21Z
git_sha: 53b4442
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build the 42,203,504-byte release containing dense Qwen3 Q/K RMSNorm support,
upload it content-addressed to:
`artifacts/smid-binary/b5/b5942a4b2d1ff1645edeb6e57637a9de0336ec53c89c44637ca06d308980d22d`,
and pin L1 to that exact object.

## Verify

- Complete local component suite selected 23 cases and passed all 23 in CPU
  fallback mode.
- This host has no `nvcc` or NVIDIA device, so the result is not strict CUDA
  validation.
- L1 dry-run parsed one spot job under the campaign ceilings.
- Read-only preflight found the exact artifact in bucket `smid-test`.
- Vast reported zero active instances and zero account volumes.
- Five compatible spot offers were available; cheapest was $0.0422/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance or persistent volume was provisioned.

## Next

With fresh explicit approval, strict CUDA L1 can exercise this exact release.
Continue the local family audit without paid provisioning.
