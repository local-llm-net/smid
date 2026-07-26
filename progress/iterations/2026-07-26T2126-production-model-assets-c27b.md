# production-model-assets
kind: iteration   agent: codex   ts: 2026-07-26T21:26:14Z
files: [crates/smid-runtime/src/chat_template.rs, crates/smid-runtime/src/server.rs, campaigns/l3-serve.yaml, campaigns/l4-bench.yaml, campaigns/l4-bench-diag.yaml, campaigns/l4-smoke-batch8.yaml, campaigns/l4-smoke-smollm2.yaml]

## Change

Added `SMID_REQUIRE_MODEL_ASSETS=1` to every GPU serve and benchmark campaign.
When enabled for a real `.smid` artifact, server startup now requires a
parseable embedded tokenizer and syntactically valid chat template.

Split chat rendering into strict and fallback entry points. Release serving
uses strict rendering and returns a structured `model_input_error` if template
execution or tokenization fails. Synthetic/local plumbing retains the existing
flat-join and BOS fallback behavior.

## Why

A process can be CUDA-backed yet still produce meaningless quality and latency
results if the artifact omitted `tokenizer.json`, lacks a chat template, or
silently falls back after a template/tokenizer error. Release health must mean
that the complete model input path is ready, not only that kernels compiled.

## Verify

- Regression covers fail-closed behavior for missing tokenizer and malformed
  template, plus permissive behavior outside strict release mode.
- `cargo test -p smid-runtime`: 50 passed.
- Runtime clippy `-D warnings`, formatting, and diff integrity pass.
- All five affected L3/L4 campaigns parse with `smid orchestrate --dry-run`;
  no instance was provisioned and no spend was incurred.

## Next

Run the full workspace gate and push. Continue API compatibility and request
validation, then assess local model-family compile coverage before requesting
any new release-gate spend.
