# gemma1-dev-cache-reclaim
kind: iteration   agent: codex   ts: 2026-07-28T08:56:36Z
git_sha: 3ce1b55
files: [target/debug]

## Change

- Removed only the reproducible Cargo development-profile cache after the Gemma 1 full quality gate and push.

## Verify

- `cargo clean --profile dev` removed 13,421 files and 8.9 GiB.
- Free workspace storage increased from 103 GiB to 112 GiB.
- Release artifacts, the retained schema-v9 Qwen build, Hugging Face cache, credentials, object storage, Vast instances, and Vast volumes were untouched.

## Next

- Rebuild dev artifacts on demand while adding real-checkpoint model-family coverage; retain only durable or expensive-to-reproduce assets.
