# nvcc-clean-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T09:44:00Z
git_sha: fec40e0
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 41,643,920-byte warning-clean CUDA helper release, then
pin L1 to:
`artifacts/smid-binary/1f/1f8c58537a630196fe5f53c1a30b982cf12c8984f1fa787490653bfb27bfc011`.

## Verify

- Six-tag release slice selected 12 cases and passed all 12 locally.
- The generated representative module compiled under CUDA 12.6 nvcc with all
  warnings promoted to errors.
- Read-only preflight passed: artifact present, zero active/smid instances,
  zero volumes, five offers, cheapest $0.0304/hour.
- Projected spend was $0.01 under the hard $0.20 ceiling.
- No instance was provisioned.

## Next

Obtain fresh approval and execute the strict six-tag CUDA slice; then ingest
its result and continue from the first hardware-observed mismatch or bottleneck.
