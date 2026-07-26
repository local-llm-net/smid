# device-output-no-memset
kind: iteration   agent: codex   ts: 2026-07-26T23:35:00Z
git_sha: b56dceb
files: [crates/smid-runtime/src/engine.rs, crates/smid-codegen-cuda/src/kernels.rs]

## Change

Allocate fully-overwritten CUDA outputs without an eager zero-fill across
weighted, tensor-core, fused, constant-folded, and activation kernels. Keep
capacity-style K/V cache allocations zero-initialized. Centralize the unsafe
full-overwrite contract and document every call site.

Correct standalone Softmax codegen so the launch grid owns the row count rather
than incorrectly comparing `row` with the last-dimension width. Replace the
bit-cast integer `atomicMax` with a float-correct shared partial reduction,
including all-negative rows.

## Why

On GPUs with memory-pool support cudarc already uses `cudaMallocAsync`, but
`alloc_zeros` still schedules a device memset before every output kernel. The
kernel then overwrites the same bytes, adding a redundant device operation to
nearly every projection and activation in every generated token.

The old Softmax row guard left valid rows unwritten whenever row count exceeded
width; zero-filled allocations masked that as plausible zeros. Its integer
atomic ordering also chose the wrong maximum for all-negative inputs.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 476 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Focused codegen regression proves Softmax has no width-as-row guard and no
  integer `atomicMax`.
- Runtime has no eager-zero output allocations remaining; only initial/grown
  K/V capacity buffers retain `alloc_zeros`.

## Next

Build, upload, pin, and read-only preflight the refreshed strict-device L1
artifact. A paid CUDA correctness/timing run still requires fresh approval.
