# fail-closed-model-layouts
kind: iteration   agent: codex   ts: 2026-07-25T21:29:16Z
git_sha: b4cc361
files: [crates/smid-ingest/src/ir_builder.rs,crates/smid-ingest/src/pipeline.rs,crates/smid-cli/tests/e2e.rs,docs/03-ingestion.md,docs/development/progress-analysis.md,docs/roadmap/phase-1-exact-spec.md]

## Change

- Replaced `ModelConfig::from_meta`'s optional/silent architecture fallback with
  typed, actionable resolution errors.
- Explicit unknown types, Mixtral, and unimplemented DeepSeek variants no longer
  compile as Llama or dense Mistral.
- Added executable-layout validation for every weight operand emitted by every
  layer, the final norm, embeddings, and untied LM head.
- Rejects checkpoint biases and MoE tensors that the current lowering would
  otherwise discard.
- Made `build_model_ir` return `Result` and validate real metadata instead of
  panicking for one family while accepting other incompatible layouts.
- Corrected the architecture matrix and Phase-1 status to expose Qwen's
  bias-aware lowering gap.

## Why

Nominal family routing is worse than an explicit unsupported error when it can
produce a plausible binary with missing model behavior. In particular, common
Qwen checkpoints contain projection biases and Mixtral requires expert routing.
Neither may be benchmarked for quality until those operands have executable IR
and runtime/codegen support.

## Verify

- Unknown `model_type`, absent `model_type`, Mixtral, and DeepSeek-v3 fixtures
  fail with an identifying error.
- A complete one-layer Llama fixture validates; removing one V-projection
  returns the exact missing tensor name.
- Bias and MoE fixtures fail with the unsupported executable capability.
- `cargo check --workspace --all-targets`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test --workspace --all-features` — 390 passed, 0 failed, 1 ignored
- `cargo fmt --all -- --check`
- `git diff --check`

No instance was provisioned and no provider or object-storage state was mutated.

## Next

Add bias-aware linear IR/runtime/CUDA lowering to unlock real Qwen 2/2.5
checkpoints, then implement Phi-3 fused QKV/gate-up layouts and Gemma 2's
alternating attention/scaling policy. Rebuild schema-current artifacts before
any paid GPU validation.
