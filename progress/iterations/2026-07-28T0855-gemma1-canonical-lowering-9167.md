# gemma1-canonical-lowering
kind: iteration   agent: codex   ts: 2026-07-28T08:55:41Z
git_sha: f5aa371
files: [crates/smid-ingest/src/ir_builder.rs:410,crates/smid-ingest/src/ir_builder.rs:1311,crates/smid-ingest/src/ir_builder.rs:2629,docs/03-ingestion.md:33]

## Change

- Added exact Gemma 1 ingestion and IR lowering for canonical two-norm pre-norm blocks, explicit GQA head dimensions, default modern RoPE parameters, GELU-tanh gated MLPs, scaled embeddings, tied LM heads, and `1 + gamma` RMSNorm.
- Kept Gemma 2/3 four-norm behavior separate and made unsupported Gemma 1 attention, softcap, layer-policy, partial-rotary, and scaled-RoPE variants fail closed.
- Added focused execution and rejection coverage and updated the supported-family matrix.

## Why

- `model_type: gemma` was previously rejected even though its operators were already representable. The dedicated lowering now matches the canonical Gemma implementation and configuration: [modeling_gemma.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma/modeling_gemma.py) and [configuration_gemma.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma/configuration_gemma.py).

## Verify

- `cargo test --workspace --no-fail-fast --quiet`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Result: green; smid-ingest 31/31, runtime 101/101, component suite 20 passed and 1 intentionally ignored.
- Cloud spend: $0.00; no instance, volume, or object-store mutation.

## Next

- Add a real Gemma-family checkpoint ingest/parity fixture, then use the coverage map to select the next high-impact model-family or performance gap. Any paid GPU provision remains separately gated.
