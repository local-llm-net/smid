# multipart-abort-cleanup
kind: iteration   agent: codex   ts: 2026-07-25T22:59:00Z
git_sha: b63be5d
files: [crates/smid-storage/src/backend.rs]

## Change

- Wrapped every multipart step after upload creation in one fallible operation.
- On file-read, part-upload, ETag, or completion failure, the storage client now
  aborts the exact content-addressed key and upload ID it created.
- Preserves both errors when the original transfer and cleanup request fail.

## Why

S3-compatible providers retain uploaded parts until completion or abortion.
The previous error path returned immediately and could leave invisible,
billable fragments after a network or completion failure. Exact-target cleanup
keeps large model uploads bounded without deleting completed objects or
touching unrelated multipart sessions.

## Verify

- `cargo test -p smid-storage` — 22 passed
- `cargo clippy -p smid-storage --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`

The already-running schema-v7 Qwen upload continues under the previously built
client and remains separately monitored. No Vast instance was provisioned and
campaign spend remains $0.

## Next

Finish the immutable model upload, require successful object-store and Vast
preflight checks, then launch only the approved two-job H100 L4 campaign under
its hard $20 session ceiling.
