# ragged-cross-request-prefill
kind: iteration   agent: codex   ts: 2026-07-27T10:22:03Z
git_sha: 01e400a
files: [crates/smid-runtime/src/engine.rs, crates/smid-runtime/src/scheduler.rs, crates/smid-codegen-cuda/src/kernels.rs, crates/smid-codegen-cuda/src/emitter.rs, crates/smid-component-tests/src/l1.rs, crates/smid-cli/src/main.rs]

## Change

Batch newly admitted prompts of unequal lengths into one request-major model
pass. The engine carries explicit per-token positions and per-request row spans
through independent causal KV caches. CPU attention slices each span into the
existing exact multi-token reference; CUDA appends all ragged K/V rows once and
launches one three-dimensional attention grid per layer.

The scheduler now applies each request's own greedy or sampled first-token
policy to its final logits row. Failed batch attempts restore pristine cache
state before request-local fallback. The single-request fallback also restores
cache state and preserves sampling on the final prompt row.

## Verify

- Unequal two- and three-token prompts match isolated prefill logits exactly;
  request caches contain only their own K rows and exact step counts.
- Mixed seeded-sampling and greedy scheduler requests retain independent
  first-token semantics through ragged prefill.
- A new strict `RaggedPrefillAttention` L1 case compares three unequal request
  spans against independent causal references and requires exactly one packed
  K/V launch, one attention launch, and one metadata allocation.
- CUDA 12.6 nvcc compiled the generated helper module for sm_80 with all
  warnings promoted to errors.
- Full workspace tests passed, including 60 CUDA-codegen tests, 83 runtime
  tests, and the pre-existing single ignored component test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.

## Next

Build and upload the release, run the enlarged local six-tag slice, pin the
artifact, and perform read-only L1 preflight. Hardware execution still requires
fresh explicit approval.
