# nvcc-batch-helper-gate
kind: iteration   agent: codex   ts: 2026-07-27T09:38:00Z
git_sha: 5c4822c
files: [crates/smid-codegen-cuda/src/emitter.rs, crates/smid-codegen-cuda/src/kernels.rs]

## Change

Add an end-to-end emitted-module regression containing ordinary RoPE,
explicit-position RoPE, attention, batched attention, and batched K/V helpers.
Make zero-softcap attention omit the softcap expression at codegen time instead
of emitting a compile-time division by zero behind a dead CUDA branch.

## Why

Local CUDA 12.6 compilation of the generated helper module succeeded but
reported division-by-zero warnings for the overwhelmingly common
`score_softcap = 0` configuration. Warning-free PTX is a stronger gate and
prevents stricter toolchains from rejecting otherwise valid kernels.

## Verify

- Generated helper module compiles to sm_80 PTX under CUDA 12.6 nvcc with
  `-Werror all-warnings`.
- `cargo test --workspace --no-fail-fast --quiet`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- No GPU or paid instance was required.

## Next

Rebuild and pin the warning-clean artifact, then repeat read-only strict-slice
preflight. A fresh explicit approval remains required before CUDA execution.
