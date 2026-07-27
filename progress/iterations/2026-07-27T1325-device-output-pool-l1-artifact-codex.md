# device-output-pool-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T13:25:00Z
git_sha: df0d3c3
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 42,038,488-byte release containing bounded transient CUDA
output reuse and health telemetry, then pin L1 to:
`artifacts/smid-binary/68/686712932fab1dab925a9bd8f659861c3a3f978cee018b128b76925a69db153f`.

## Verify

- The strict six-tag release slice selected 13 cases and passed all 13 locally
  with the explicit 256 MiB device-output cache bound.
- Offline campaign planning produced exactly one selected L1 job.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported zero active instances and zero smid-labelled instances.
- No persistent account volumes were present or configured for the campaign.
- Five compatible spot offers were available; the cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute the strict CUDA slice and then a
multi-token serve/decode lane that proves non-zero output-pool reuse telemetry.
Otherwise continue offline by reducing remaining per-projection launch overhead
through safe fusion or executable library-backend dispatch.
