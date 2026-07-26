# model-config-fail-closed
kind: iteration   agent: codex   ts: 2026-07-26T21:57:25Z
files: [crates/smid-ingest/src/ir_builder.rs, docs/03-ingestion.md]

## Change

Generalized unsupported RoPE-scaling rejection from Phi-3 alone to every
recognized family. Llama, Mistral, Qwen, Phi, Gemma, and dense DeepSeek
checkpoints now fail closed when `rope_scaling` is non-null because the current
IR only represents standard RoPE.

Non-Gemma lowerings now require their declared activation to be SiLU, and all
families validate positive finite `rope_theta`/`rms_norm_eps` plus a nonzero
context length. Updated the support table so Llama 3.1/3.3 scaled-RoPE variants
are not advertised as executable yet.

## Why

Silently discarding a model configuration field produces a structurally valid
binary with incorrect logits. Scaled RoPE is especially dangerous: short smoke
prompts can appear plausible while long-context quality is fundamentally wrong.
Adding scaled RoPE requires an explicit IR-contract design/review under the
repository's architectural-change rule; rejecting it is the correct current
behavior.

## Verify

- Regression covers non-null scaling rejection across all six routed families.
- Regression covers activation, RoPE base, context length, and RMS epsilon
  assumptions.
- `cargo test -p smid-ingest`: 20 passed.
- Ingest clippy `-D warnings`, formatting, and diff integrity pass.

## Next

Run the full workspace gate and push. Scaled-RoPE implementation remains an
architectural-review item; standard-RoPE Qwen2.5 and SmolLM2 local checkpoints
remain accepted.
