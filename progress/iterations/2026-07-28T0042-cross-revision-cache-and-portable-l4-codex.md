# cross-revision-cache-and-portable-l4
kind: iteration   agent: codex   ts: 2026-07-28T00:42:51Z
git_sha: 35e7e1b
files: [Dockerfile.build, campaigns/l4-bench.yaml]

## Change

Make the shared Docker release-target cache safe across source revisions by
refreshing workspace source and manifest mtimes before Cargo's release build.
This prevents an older source snapshot from accepting newer cached workspace
rlibs solely because copied/archive mtimes appear unchanged.

Rebuild exact commit `c68043b` from an isolated source archive after enforcing
that freshness boundary. Upload its 32,090,792-byte, schema-v9 portable binary
to:
`artifacts/smid-binary/c4/c4b4646bda76c94cb942fcfa488bedf2abe08e7872f39518b634bf6e933e9212`,
then replace L4's native GLIBC 2.39 binary while preserving the existing
15,238,812,677-byte schema-v9 Qwen model object.

## Why

The first historical rebuild reproduced the cache bug: Cargo combined cached
schema-v10 `smid-ir` with schema-v9 `smid-runtime` and failed on an impossible
`RopeScaling::Linear` exhaustiveness error. The archived source and model
header both proved schema v9. Forcing workspace freshness made every workspace
crate rebuild from the intended revision and closed this cross-schema hazard.

## Verify

- The corrected historical builder compiled every workspace crate and
  completed successfully.
- The published schema-v9 ELF requires at most GLIBC 2.30; the Ubuntu 22.04
  CUDA image provides GLIBC 2.35.
- The retained Qwen model header declares schema 9 and binary kind 2.
- Rebuilding current schema-v10 with the safeguard produced the byte-identical
  already-present `07…ec6` artifact.
- `docker buildx build --check` reported no Dockerfile warnings.
- L4 dry-run retained exactly two H100/Qwen jobs and the existing acceptance
  gates.
- Read-only preflight found both artifacts, zero active/smid instances, zero
  volumes, and two compatible H100 offers; cheapest was $3.0053/hour.
- Projected full-wall spend was $6.01 under the hard $20 session ceiling.
- No instance or persistent volume was provisioned.

## Next

Commit and push the release-cache and portable-L4 repair. Strict H100 L4 still
requires fresh explicit approval; continue local model-family coverage and
artifact-integrity work without spending.
