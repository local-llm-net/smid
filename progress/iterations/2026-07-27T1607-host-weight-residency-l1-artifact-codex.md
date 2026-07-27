# host-weight-residency-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T16:07:33Z
git_sha: 121e458
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 42,169,176-byte release containing zero-copy packed
weight reads, post-CUDA host projection pruning, and host-residency health
telemetry, then pin L1 to:
`artifacts/smid-binary/bb/bb3cbfe0cf20f662d1720170da6ef8276a2ab0787cac0785c695bbd755b06236`.

## Verify

- The complete local component suite selected 23 cases and passed all 23 in
  CPU fallback mode.
- This host lacks `nvcc` and an NVIDIA device, so this is not strict hardware
  validation and does not measure CUDA-side retained bytes.
- Read-only preflight found the exact artifact in bucket `smid-test`.
- Vast reported one active account instance but zero smid-labelled instances;
  the unrelated instance was not modified.
- No persistent account volumes were present or configured for this campaign.
- Five compatible spot offers were available; cheapest was $0.0156/hour.
- Projected full-wall spend rounded to $0.00 under the hard $0.20
  selected-plan ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute strict CUDA L1 using this exact artifact.
Before L4, add a real-model acceptance ceiling for `host_weight_bytes` and
observe it on the Qwen checkpoint.
