# qwen25-sliding-policy-correctness
kind: iteration   agent: codex   ts: 2026-07-28T09:02:47Z
git_sha: 152d344
files: [crates/smid-ingest/src/ir_builder.rs:572,crates/smid-ingest/src/ir_builder.rs:2040,docs/03-ingestion.md:30]

## Change

- Normalize Qwen 2/2.5 raw configs that retain a numeric `sliding_window` while explicitly setting `use_sliding_window: false` to full attention (`window_size = 0`).
- Reject genuinely enabled or per-layer Qwen 2 sliding attention until that layer policy has an exact lowering, and reject malformed non-boolean enable flags.
- Add a regression mirroring the locally cached Qwen2.5-7B-Instruct release-gate config (`sliding_window: 131072`, `max_window_layers: 28`, `use_sliding_window: false`) plus fail-closed coverage.

## Why

- The L4 checkpoint stores a legacy numeric window even though the feature is disabled. Hugging Face Qwen2 config initialization explicitly replaces that hint with `None` when `use_sliding_window` is false and derives per-layer policies only when enabled: [configuration_qwen2.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/configuration_qwen2.py).
- Smid now preserves the exact full-attention semantics of the real 7B checkpoint and cannot silently treat an enabled mixed-window variant as the supported dense full-attention graph.

## Verify

- Focused Qwen ingest suite: 6/6 passed.
- `cargo test --workspace --no-fail-fast --quiet` passed; smid-ingest 34/34 and runtime 101/101.
- `cargo clippy --workspace --all-targets -- -D warnings` passed.
- `cargo fmt --all -- --check` and `git diff --check` passed.
- Cloud spend: $0.00; no instance, volume, object-store, or credential mutation.

## Next

- Validate the cached real Qwen2.5 checkpoint through the metadata/IR pipeline without duplicating its 15 GB weights, then continue exact model-family and L4 correctness hardening. Paid GPU execution remains separately gated.
