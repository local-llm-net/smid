# bounded-family-artifact-batch
kind: iteration   agent: codex   ts: 2026-08-03T09:57:37Z
files: [/tmp/smid-family-artifact-batch.md]

# Bounded family artifact batch

## Outcome

- Added `smid compile-matrix` for repeatable multi-family production. It accepts repeated `MODEL_ID=CHECKPOINT` cells, assigns stable collision-resistant output directories, isolates compilers in bounded worker processes (`--jobs` hard-capped at 1–4), collects failures across the batch, and emits one campaign-ready artifact map.
- Added a no-work `--dry-run`, fail-closed reuse of publication-valid archives, explicit `--force` rebuild behavior, bounded failure-log tails, duplicate/missing checkpoint validation, and single-pass archive hashing.
- Added `campaigns/l3-family-smoke.yaml`, a three-cell A100 deployment probe spanning dense Qwen, Llama, and Phi checkpoint layouts.
- Changed model publication above 512 MiB from archive-sized single-PUT buffers to streamed 100 MiB multipart parts, bounding concurrent uploader memory well below model size.

## Real family artifacts

- Qwen/Qwen2.5-0.5B-Instruct: 996,567,643 bytes, 290 tensors, 988,065,536 weight bytes; `artifacts/model-weights/0e/0eced773a226c7d9c84a62a71436c6b718505b0a54984416aefca6f28b71ea49`; upload 200,494 ms.
- TinyLlama/TinyLlama-1.1B-Chat-v1.0: 2,203,170,697 bytes, 201 tensors, 2,200,096,768 weight bytes; `artifacts/model-weights/ea/ead38ca60de5abc35da1d9bd59181f3bf00e19846c16fa02dd6705b953a6b1b0`; streamed upload 494,311 ms.
- microsoft/Phi-3-mini-4k-instruct: 7,644,847,338 bytes, 195 tensors, 7,642,159,104 weight bytes; `artifacts/model-weights/f5/f54bb99d29dd939d0ac5c53b356f23b93627ee3295069223ee6db0e876d38575`; streamed upload 1,881,226 ms.
- All three current-schema archives passed exact embedded identity, tokenizer, chat-template, tensor metadata, and final remote-presence verification.

## Storage and compute controls

- The first medium-object attempt exposed the old sub-4 GiB in-memory upload path. It was interrupted safely before retrying with the new multipart threshold; content-addressing prevented overwrite risk.
- Qwen and TinyLlama were compiled concurrently; Phi-3 ran alone as the heavyweight cell. The reusable matrix subsequently validated the complete three-family set with two bounded workers.
- Removed only ignored/reproducible `build-family` and symlink-only `build-family-matrix` outputs after remote verification. Cached source checkpoints remain intact and the matrix command can rebuild the products.
- No GPU instance was provisioned and no GPU spend was incurred.

## Read-only campaign preflight

- Portable runtime plus all three model objects are present in `smid-test`.
- Account state: zero active instances, zero smid-labelled instances, and no configured persistent volume.
- Two compatible A100-40GB spot offers; cheapest $0.4015/hour.
- Three planned serve-probe cells project to $0.50 at full wall time, below the $1.20 hard session ceiling.

## Validation

- `compile-matrix --dry-run` resolved all three stable cell paths without work.
- Real three-family reuse/manifest run passed and produced the pinned campaign map.
- New planning, worker-bound, failure-tail, and multipart-threshold tests pass; CLI total is 70 unit tests.
- Full workspace check, test, strict clippy, formatting, and diff gates pass.
