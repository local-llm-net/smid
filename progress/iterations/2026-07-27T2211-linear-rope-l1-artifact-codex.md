# linear-rope-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T22:11:16Z
git_sha: 5b8567b
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build the 42,212,376-byte release whose fixed L1 verifier includes the Gemma 3
linear-RoPE case, upload it content-addressed to:
`artifacts/smid-binary/88/881e9e9cc10cfdf673f384c19d3fa1a0825175d612c89e3fe8b0dfe118250a32`,
and pin L1 to that exact object.

## Verify

- Complete local component suite selected 24 cases and passed all 24 in CPU
  fallback mode, including factor-8 linear RoPE.
- This host has no `nvcc` or NVIDIA device, so the result is not strict CUDA
  validation.
- Read-only preflight found the exact artifact in bucket `smid-test`.
- Vast reported zero active instances and zero account volumes.
- Five compatible spot offers were available; cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance or persistent volume was provisioned.

## Next

With fresh explicit approval, strict CUDA L1 now genuinely exercises the new
linear-RoPE path. Continue local model-family and real-checkpoint validation.
