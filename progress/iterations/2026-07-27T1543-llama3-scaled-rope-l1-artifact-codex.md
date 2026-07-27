# llama3-scaled-rope-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T15:43:30Z
git_sha: fe4729f
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 42,162,576-byte schema-v9 Llama 3.1/3.3 scaled-RoPE
release, then pin L1 to:
`artifacts/smid-binary/52/5216e86ff0e99f1b8ae7ba3df3f4492264ab4e331a1810f2b0f456d994fca58c`.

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
