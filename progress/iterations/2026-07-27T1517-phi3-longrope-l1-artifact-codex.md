# phi3-longrope-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T15:17:41Z
git_sha: 77e013a
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 42,152,248-byte schema-v8 Phi-3 LongRoPE release, then
pin L1 to:
`artifacts/smid-binary/a1/a196fd4bab7fc1902e94ea71a12157e9a83a9cf2138c6bb34f07986237130a07`.

## Verify

- The complete local component suite selected 23 cases and passed all 23 in
  CPU fallback mode.
- This host lacks `nvcc` and an NVIDIA device, so this is not strict hardware
  validation.
- Offline campaign planning selected exactly one L1 job with all nine kernel
  tags.
- Read-only preflight found the exact artifact in bucket `smid-test`.
- Vast reported zero active account instances and zero smid-labelled
  instances.
- No persistent account volumes were present or configured for this campaign.
- Five compatible spot offers were available; cheapest was $0.0202/hour.
- Projected full-wall spend rounded to $0.00 under the hard $0.20
  selected-plan ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute strict CUDA L1 using this exact artifact,
including the RoPE tag. Until then, continue offline model-family and
performance-contract work without modifying paid compute.
