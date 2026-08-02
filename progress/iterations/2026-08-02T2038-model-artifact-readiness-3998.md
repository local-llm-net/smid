# model-artifact-readiness
kind: iteration   agent: codex   ts: 2026-08-02T20:38:10Z
files: [/tmp/smid-model-manifest-iteration.md]

# Model artifact readiness

## Outcome

- Added `smid storage model-manifest` to validate current-schema `.smid` archives, require exact declared/embedded model identity, require embedded tokenizer and chat-template assets, stream-hash large archives, emit campaign-ready `smid_model_keys`, and optionally verify every content-addressed object in remote storage.
- Hardened `smid storage upload-binary --kind model-weights` so publication requires `--model-id` and performs the same identity/schema/assets checks before storage is opened. Non-model artifacts reject `--model-id`.
- Aggregates all local validation failures and checks remote objects concurrently, making family batches actionable in one pass.

## Artifacts and storage

- Rebuilt `HuggingFaceTB/SmolLM2-135M-Instruct` with schema v10: 271,621,746 bytes, 272 tensors, 269,030,016 weight bytes. Published at `artifacts/model-weights/79/79c56be19ad0292d28882cec00d989b4521ba47706d23715e25661f2de06f011` in 45,963 ms.
- Rebuilt `Qwen/Qwen2.5-7B-Instruct` with schema v10: 15,238,812,677 bytes, 339 tensors, 15,231,233,024 weight bytes. Published with multipart upload at `artifacts/model-weights/24/24a9ddd965a1dd2d23eaa0ad648c1eb0293951849cf49de171d36b0764f3298e` in 2,930,062 ms.
- Final read-only manifest verification reports both remote objects present.
- Removed only two confirmed ignored stale local archives: schema-v3 `build/model.smid` and generic-identity `build-qwen-v10/model.smid`. Corrected archives and source checkpoints remain available; remote writes were additive and content-addressed.

## Campaign readiness

- Repinned L3 SmolLM2 and L4 SmolLM2/Qwen campaigns to the current portable runtime (`c19f260781a6ec08935f114ff205d84e80bd463c`) and the validated model objects.
- All five affected campaign dry-runs pass.
- Read-only L3 preflight: both artifacts present, zero active/smid-labelled instances, no volumes, two A100-40 spot offers, cheapest $0.4015/hour, projected full-wall $0.17, hard cap $0.50.
- Read-only L4 Qwen preflight: both artifacts present, zero active/smid-labelled instances, no volumes, five H100 on-demand offers, cheapest $2.4027/hour, projected two-cell full-wall $4.81, hard cap $20.
- No GPU instance was provisioned and no GPU spend was incurred in this iteration.

## Validation

- Three focused model-manifest/publication tests pass.
- Full `cargo check --workspace --all-targets` passes.
- Full `cargo test --workspace --no-fail-fast` passes.
- Full strict clippy, formatting, and diff checks pass.
