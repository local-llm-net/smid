# real-qwen25-ingest-determinism
kind: iteration   agent: codex   ts: 2026-07-28T09:04:26Z
git_sha: 7cdb94b
files: [.hf-cache/Qwen_Qwen2.5-7B-Instruct/config.json,crates/smid-ingest/src/pipeline.rs:14]

## Change

- Exercise the cached 15,242,811,313-byte Qwen2.5-7B-Instruct checkpoint through the current `smid ingest` metadata, config, required-weight, tensor-shape, graph-construction, SSA-validation, and archive path.
- Run ingestion twice into isolated temporary directories and compare the archives byte-for-byte, without duplicating checkpoint weights or mutating the retained schema-v9 compiled model.
- Remove the two 54,832-byte temporary IR directories and the reproducible Cargo dev-profile cache after validation.

## Verify

- Both real-checkpoint ingests succeeded against all four safetensors shards and the exact cached release config.
- Both archives were 54,832 bytes with SHA-256 `244ee53ef984ecfb0735f786c14a2c112fb0fad898f8f235c78a4d0a38f7a99a`; `cmp` returned success.
- This proves deterministic IR plus complete operand/shape and SSA validation for the L4 Qwen checkpoint; it is not a GPU performance or logits-parity result.
- `cargo clean --profile dev` removed 13,421 files and 8.9 GiB; free workspace storage rose from 103 GiB to 112 GiB.
- Worktree remained synchronized with `origin/main`; cloud spend and mutations were $0.00 / none.

## Next

- Continue the no-spend model-family audit and L4 harness correctness work. Preserve the single cached Qwen checkpoint and schema-v9 compiled model; do not provision paid GPU compute without the campaign gate.
