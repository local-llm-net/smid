# benchmark-acceptance-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T14:28:01Z
git_sha: f222264
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 42,115,416-byte release containing the served-model
fusion acceptance contract, then pin L1 to:
`artifacts/smid-binary/bd/bd33f2e70e88fa116e72e2a076344fad726ce3bcfa7a59a5a0906787696eee4a`.

## Verify

- The local six-tag slice selected exactly 14 cases and passed all 14 in CPU
  fallback mode.
- This host still lacks `nvcc` and an NVIDIA device, so the local result is
  not represented as strict hardware validation.
- Offline campaign planning produced exactly one selected L1 job.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported zero active instances and zero smid-labelled instances.
- No persistent account volumes were present or configured for the campaign.
- Five compatible spot offers were available; the cheapest was $0.0422/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute the strict CUDA slice using this exact
artifact. Require the learned-bias case to increment its pattern-specific
counter before enabling the Qwen L4 fusion flags; keep improving other
model-family topology and benchmark acceptance offline meanwhile.
