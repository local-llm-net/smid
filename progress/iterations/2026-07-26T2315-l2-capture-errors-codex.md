# l2-capture-errors
kind: iteration   agent: codex   ts: 2026-07-26T23:15:00Z
git_sha: e3f9330
files: [crates/smid-component-tests/src/l2.rs]

## Change

Propagate L2 observer activation-read failures with the exact operation and
node ID instead of replacing failed device-to-host reads with an empty output
fingerprint.

## Why

An empty fallback could make a GPU capture look valid and move the reported
divergence away from the actual failing boundary. L2 is the diagnostic layer
used to avoid repeated paid runs, so capture integrity must fail closed.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 456 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Injected observer-read failure is returned with `MatMul node 0` context and
  its original dtoh diagnostic.

## Next

Audit the L2 reference-versus-real execution path for other shared-path
comparisons that can trivially agree without exercising a compiled backend.
