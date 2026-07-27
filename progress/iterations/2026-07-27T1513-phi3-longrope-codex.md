# phi3-longrope
kind: iteration   agent: codex   ts: 2026-07-27T15:13:57Z
git_sha: ff24323
files: [crates/smid-ir/src/ops.rs, crates/smid-ir/src/archive.rs, crates/smid-ingest/src/ir_builder.rs, crates/smid-runtime/src/engine.rs, crates/smid-codegen-cuda/src/kernels.rs, crates/smid-codegen-cpu/src/kernels.rs]

## Change

Add a schema-v8 Phi-3 LongRoPE contract with validated short/long per-pair
factor schedules, original-context metadata, and attention scaling. Select one
schedule for each forward from its maximum absolute position, matching dynamic
LongRoPE behavior for decode, contiguous prefill, ragged prefill, and
independently aged batches. Execute the contract in the Rust CPU runtime and
emitted CUDA/AMX/AVX-512/SVE2 kernels.

## Verify

- Ingestion accepts legacy `type` and current `rope_type` LongRoPE configs,
  prioritizes the top-level original context length, derives the default
  attention factor, validates factor count/domain, and keeps every other
  family's scaled-RoPE config fail-closed.
- Schema-v8 archive round-trip preserves every LongRoPE parameter.
- CPU regressions prove that a prefill crossing the original-context boundary
  uses the long schedule for every row in that invocation.
- Irregular-position engine execution uses the batch maximum sequence length.
- Generated CPU and CUDA source contains both schedules, split-half rotation,
  the runtime schedule flag, and cosine/sine attention scaling.
- Full workspace tests passed with one existing diagnostic component test
  ignored.
- Workspace clippy with `-D warnings`, rustfmt check, and `git diff --check`
  passed.
- This host has no `nvcc` or NVIDIA device, so emitted CUDA remains pending
  strict hardware validation.

## Next

Build and upload a release artifact containing schema-v8 LongRoPE, pin the L1
campaign to its immutable hash, and run read-only Vast/storage preflight. Do
not provision paid compute without fresh explicit approval.
