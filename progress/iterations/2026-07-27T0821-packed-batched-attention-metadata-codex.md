# packed-batched-attention-metadata
kind: iteration   agent: codex   ts: 2026-07-27T08:21:00Z
git_sha: 0257550
files: [crates/smid-codegen-cuda/src/kernels.rs, crates/smid-runtime/src/engine.rs]

## Change

Replace batched attention's four per-layer metadata arrays with one
interleaved `uint64_t` buffer containing K pointer, V pointer, sequence length,
and past length for each request. Update the CUDA ABI and runtime launch from
seven arguments to four.

## Why

Every attention layer in every batched decode step allocated and uploaded four
tiny device buffers independently. For a 28-layer model that is 112 metadata
allocations/transfers per token before accounting for actual attention work.
One packed upload preserves the same request/cache mapping with one quarter of
the transfer setup.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 479 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Codegen regression locks the four-word CUDA metadata ABI and rejects the old
  pointer/length arrays.
- Runtime packing regression verifies multiple requests remain correctly
  interleaved and isolated.

## Next

Build, upload, pin, and read-only preflight the refreshed strict-device
artifact. Then audit the remaining N-per-request K/V append launches for a
single batched copy kernel.
