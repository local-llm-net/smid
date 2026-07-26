# adversarial-softmax-l1
kind: iteration   agent: codex   ts: 2026-07-26T23:37:00Z
git_sha: 0fca43c
files: [crates/smid-component-tests/src/l1.rs, crates/smid-cli/src/main.rs, campaigns/l1-real.yaml]

## Change

Add a deterministic 33-row by 16-wide all-negative Softmax component case to
the paid L1 suite. The Softmax tag now selects both the ordinary mixed-sign
case and this adversarial shape/value case.

## Why

The prior 4x16 case could not detect either corrected CUDA defect: its row
count did not exceed width, and mixed-sign data usually gave the integer
bit-cast `atomicMax` a positive value that happened to order correctly.
Hardware verification now fails if valid rows are skipped or an all-negative
maximum is reduced with integer ordering.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 477 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Local `component-tests kernels --only-tag kernel:softmax` selected two cases;
  both passed through the no-CUDA fallback.
- The fixed paid suite contains 19 cases and exactly two Softmax cases.

## Next

Build and upload the 19-case release, pin the content-addressed artifact, and
repeat five-tag read-only preflight. Do not provision without fresh approval.
