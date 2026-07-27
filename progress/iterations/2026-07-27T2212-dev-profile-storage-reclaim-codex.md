# dev-profile-storage-reclaim
kind: iteration   agent: codex   ts: 2026-07-27T22:12:15Z
git_sha: 9ba71c6
files: [target/debug]

## Change

Remove only reproducible Cargo dev-profile artifacts after the completed full
test cycles. `cargo clean --profile dev` deleted 33,361 files totaling 22.2
GiB. The optimized release artifact, retained schema-v9 Qwen build, HF source
checkpoint, repository, and uploaded content-addressed objects were preserved.

## Verify

- `target` fell from 24 GiB to 2.7 GiB.
- Workspace free space rose from 139 GiB to 159 GiB.
- The git worktree remained clean.

## Next

Rebuild dev artifacts on demand. Keep the single current Qwen model build and
its source checkpoint until the next real-model validation supersedes them.
