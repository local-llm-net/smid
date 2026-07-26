# compile-time-fusion-index
kind: iteration   agent: codex   ts: 2026-07-26T23:34:00Z
git_sha: 26eb09f
files: [crates/smid-runtime/src/engine.rs]

## Change

Store the immutable codegen fusion topology on each compiled Engine and reuse
it for every forward pass. Add a direct multi-node-head-to-group index so
fused dispatch resolves its group in constant time.

## Why

The autoregressive path previously reran the full fusion pass for every
generated token, rebuilding vectors, hash maps, and hash sets from the same
unchanged model graph. It then linearly scanned all groups for each fused head.
That CPU-side graph work scales with model depth and token count but contributes
no inference value.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 475 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Fusion-index tests cover direct group indexing and singleton behavior.
- All eight Engine construction paths initialize the cached topology.

## Next

Audit the device activation allocator path: decode still creates fresh CUDA
output buffers for nearly every op and projection. Design a bounded,
request-safe reuse strategy before changing ownership or concurrency behavior.
