# fusion-health-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T14:14:24Z
git_sha: 5235f4b
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 42,070,808-byte release containing pattern-specific
fusion health telemetry, then pin L1 to:
`artifacts/smid-binary/a0/a0953dcc877b33d253534c7b089c0b53dfb85045226b66b21127609adc3f504b`.

## Verify

- The local six-tag slice selected exactly 14 cases and passed all 14 in CPU
  fallback mode.
- Strict local CUDA execution failed closed before any kernel ran because this
  host currently has neither `nvcc` nor an NVIDIA device; it is not counted as
  hardware validation.
- Offline campaign planning produced exactly one selected L1 job.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported zero active instances and zero smid-labelled instances.
- No persistent account volumes were present or configured for the campaign.
- Five compatible spot offers were available; the cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute the strict CUDA slice and require the
learned-bias case to increment its pattern-specific launch counter. In
parallel-safe offline work, add a served-model acceptance probe that checks
the static fusion topology and observes live counter growth across inference.
