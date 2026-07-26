# strict-bf16-l1-dispatch
kind: iteration   agent: codex   ts: 2026-07-26T23:30:00Z
git_sha: a2edcec
files: [crates/smid-component-tests/src/l1.rs, crates/smid-runtime/src/engine.rs, crates/smid-cli/src/main.rs, campaigns/l1-real.yaml]

## Change

Compile bf16 L1 cases through `Engine::compile_cuda_with_weights` whenever
device execution is requested, set precision flags before compilation and
dispatch, and restore them after each serialized case. Strict mode now requires
the compiled CUDA node, typed bf16 device weight, and—where requested—the WMMA
companion kernel.

Correct the tensor-core test IR to production's f32 activation ABI (the kernel
converts A tiles to bf16 in shared memory), and add both bf16-weight and
tensor-core cases to the actual 17-case paid L1 command.

## Why

The campaign advertised `kernel:matmul-naive` and
`kernel:matmul-tensorcore`, but neither case was present in the on-box suite.
Even constructor-level tests compiled precision flags too late and strict mode
explicitly exempted both families, allowing a paid green result from CPU
simulation.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 472 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- `component-tests kernels --only-tag kernel:matmul-naive` selected one
  bf16-weight case and passed locally.
- `component-tests kernels --only-tag kernel:matmul-tensorcore` selected one
  WMMA case and passed locally.
- Regression asserts the paid fixed suite contains exactly 17 cases and both
  advertised precision families.
- CUDA execution remains pending fresh paid-run approval.

## Next

Build and upload a clean release containing attention growth, device argmax,
bf16-weight, and WMMA validation. Read-only preflight those four tags together,
then provision only after fresh operator approval.
