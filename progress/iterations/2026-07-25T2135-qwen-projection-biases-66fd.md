# qwen-projection-biases
kind: iteration   agent: codex   ts: 2026-07-25T21:35:08Z
git_sha: 66fd302
files: [crates/smid-ir/src/ops.rs,crates/smid-ir/src/archive.rs,crates/smid-ingest/src/ir_builder.rs,crates/smid-algorithms/src/algorithm.rs,crates/smid-algorithms/src/op_kind.rs,crates/smid-algorithms/src/stubs.rs,crates/smid-algorithms/src/cost_model.rs,crates/smid-algorithms/src/lib.rs,crates/smid-runtime/src/engine.rs,crates/smid-codegen-cuda/src/kernels.rs,crates/smid-codegen-cpu/src/kernels.rs,crates/smid-codegen-cpu/src/apple.rs,crates/smid-cli/src/main.rs,crates/smid-cli/tests/e2e.rs,docs/03-ingestion.md,docs/development/progress-analysis.md,docs/roadmap/phase-1-exact-spec.md]

## Change

- Added schema-v5 `Op::BiasAdd`, an exact learned-vector broadcast over the
  final activation dimension.
- Qwen 2/2.5 ingestion now emits explicit Q/K/V projection-bias nodes and
  validates each vector against Q/KV head dimensions.
- Added exact algorithm selection and cost-model coverage.
- Added CPU reference execution, generated AMX/AVX-512/SVE2/Apple kernels, and
  a generated CUDA kernel.
- Wired device-resident bias upload and CUDA dispatch so the bias stays on GPU
  between projection and RoPE when device activations are enabled.
- Included bias tensors in `.smid` weight metadata and streamed binary packing.
- Added Qwen IR, binary-runtime, prefill broadcast, and CUDA structure tests.

## Why

Common Qwen checkpoints carry learned Q/K/V biases. The previous lowering
ignored them, so a Qwen binary could run while producing the wrong hidden
states. Bias is now an explicit executable operand on CPU and GPU rather than a
nominal family flag.

## Verify

- Qwen one-layer fixture emits exactly three named bias nodes.
- A binary-loaded bias `[10, 20]` maps two prefill rows
  `[1, 2, 3, 4]` to `[11, 22, 13, 24]`.
- Generated CUDA indexes `bias[i % dim]`; runtime uploads the vector once per
  node and launches over the live activation length.
- `cargo check --workspace --all-targets`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test --workspace --all-features` — 394 passed, 0 failed, 1 ignored
- `cargo fmt --all -- --check`
- `git diff --check`

No instance was provisioned and no provider or object-storage state was mutated.

## Compatibility

`Op::BiasAdd` bumps IR schema v4 to v5. Existing bucket artifacts must be
recompiled. The paid campaign remains blocked on schema-current binary/model
artifacts plus explicit spend approval.

## Next

Fuse BiasAdd into its producer projection to remove three launches per layer,
then implement Phi-3 fused QKV/gate-up layouts and Gemma 2's alternating
attention/scaling policy. Validate the next schema-current Qwen artifact against
Hugging Face before any performance claim.
