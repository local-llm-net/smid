# model-artifact-matrix
kind: iteration   agent: codex   ts: 2026-08-02T14:11:37Z
files: [crates/smid-orchestrate/src/campaign.rs,crates/smid-cli/src/main.rs,docs/development/autonomous-loop.md]

## Change

Made multi-model L3/L4 campaign matrices artifact-correct. Campaign YAML now
supports `smid_model_keys`, an exact model-id to immutable compiled `.smid`
artifact mapping. The parser rejects unknown entries, missing models, and the
ambiguous combination of multiple release models with the legacy singular
`smid_model_key`. Single-model campaigns retain full backward compatibility.

The live CLI resolves the artifact per job, preflights every distinct model
key before provider search, passes the correct key into each onstart context,
and includes that key in the execution-spec hash. Distinct model labels can no
longer silently execute the same compiled model or share a dedup result.

Updated autonomous-loop and Phase-1 docs with the multi-family schema and the
model-group economics workflow.

## Why

The campaign schema already expanded `models × gpus × workloads × layers`, but
one global `smid_model_key` was reused for every cell. This made a major-model-
family batch semantically unsafe even though its dry-run labels looked valid.
Fixing the mapping is a prerequisite to learning from larger Llama, Mistral,
Qwen, and Gemma batches.

## Verify

- `cargo check --workspace --all-targets`
- `cargo test --workspace --no-fail-fast`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Campaign regressions cover complete maps, missing mappings, ambiguous legacy
  fields, unknown models, and single-model backward compatibility.
- Artifact preflight regression checks multiple distinct content-addressed
  model inputs.
- A local six-family (Llama 3, Mistral, Qwen 2.5, Qwen 3, Gemma 2, Gemma 3) ×
  two-workload H100 dry-run expanded to 12 gated cells without credentials or
  provisioning.

No object-store state changed, no Vast instance was provisioned, and no GPU
spend was incurred.

## Next

Publish compiled artifacts per supported family, populate a real multi-family
campaign with those immutable keys, and run read-only preflight. Start silicon
with the already-pinned confidence batch; widen the L4 family matrix only after
fresh acceptance-qualified correctness and economics evidence.
