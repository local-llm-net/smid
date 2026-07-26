# l1-component-tag-filter
kind: iteration   agent: codex   ts: 2026-07-26T23:26:00Z
git_sha: 83acf41
files: [crates/smid-cli/src/main.rs, crates/smid-component-tests/src/l1.rs, crates/smid-orchestrate/src/layer.rs, campaigns/l1-real.yaml]

## Change

Add repeatable `--only-tag` filtering to `smid component-tests kernels`,
propagate orchestration tag filters into the generated L1 command, include
the filter in execution identity, and reject unknown/empty case-family
matches. Publish accurate attention and elementwise tags on the L1 campaign.

## Why

The control plane previously filtered only campaign jobs. An apparently narrow
L1 rerun still executed the entire on-box suite, while the campaign itself had
no component tags and could be filtered down to zero jobs. That defeated cheap,
diagnostic post-fix validation.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 468 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Local `component-tests kernels --only-tag kernel:attention` selected exactly
  two cases and both passed.
- L1 campaign dry-run with `--only-tag kernel:attention` selected exactly one
  job and did not provision.
- Generated onstart command preserves repeated tags with POSIX shell quoting.

## Next

Build and publish a content-addressed CUDA-capable binary, preflight the exact
`kernel:attention` L1 campaign without provisioning, and request fresh approval
before any paid instance is started.
