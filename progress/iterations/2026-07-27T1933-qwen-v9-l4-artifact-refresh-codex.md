# qwen-v9-l4-artifact-refresh
kind: iteration   agent: codex   ts: 2026-07-27T19:33:52Z
git_sha: c68043b
files: [target/release/smid, build-qwen-v9/model.smid, campaigns/l4-bench.yaml]

## Change

Build the release containing the host-weight residency benchmark contract and
publish the exact content-addressed artifact pair to bucket `smid-test`:

- 42,200,064-byte binary:
  `artifacts/smid-binary/51/5169db76fa2d64bf0bb46d65ed250809b3abd36379df4fa7dd3052edcefae7d0`
- 15,238,812,677-byte schema-v9 Qwen2.5-7B model:
  `artifacts/model-weights/e9/e9d7d30457a77ae32f42eced58a55f6a5134ba33141a63c618d879c69b00a5a4`

Refresh L4 to that compatible pair at git `c68043b` and set
`SMID_MAX_HOST_WEIGHT_BYTES=2250000000`. This allows the required Qwen F32
embedding plus small norms/biases while failing closed if device-covered
projection matrices remain resident on the host.

## Verify

- Remote `HeadObject` lengths exactly matched both local files.
- L4 dry-run parsed two H100/Qwen jobs under the existing $10/job and
  $20/session ceilings.
- Read-only preflight passed: both artifacts present, zero active Vast
  instances, zero account volumes, three compatible on-demand H100 SXM 80 GB
  offers, cheapest $2.4027/hour, projected full-wall spend $4.81.
- No GPU instance or persistent volume was provisioned.

## Next

The refreshed L4 is artifact-, residency-, and budget-gated but remains a
release-gate command. Obtain fresh explicit approval before any paid H100
launch. Meanwhile continue locally with the next high-impact model-family or
runtime performance gap.
