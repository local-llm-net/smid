# l2-dev-cache-reclaim
kind: iteration   agent: codex   ts: 2026-07-27T22:34:12Z
git_sha: 6d920e8
files: [target/debug]

## Change

Remove the rebuilt development-profile cache after the full workspace and
clippy gates completed. Preserve the 2.7 GiB release cache, the 31 MiB
portable L2 artifact, the schema-v9 Qwen build, and the shared Hugging Face
cache.

## Verify

- `cargo clean --profile dev` removed 17,687 files and 14.0 GiB.
- Free workspace storage rose to 155 GiB.
- `target` is 2.7 GiB, `dist` is 31 MiB, `build-qwen-v9` is 15 GiB, and
  `.hf-cache` is 15 GiB.
- The worktree remained clean and `main` matched `origin/main`.

## Next

Audit the next major dense model-family gap and deployment artifact
portability while retaining the exact Qwen and portable L2 assets needed for
the approved release lanes.
