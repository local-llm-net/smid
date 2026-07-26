# bf16-fused-wmma-epilogue
kind: iteration   agent: codex   ts: 2026-07-26T23:32:00Z
git_sha: 570c259
files: [crates/smid-codegen-cuda/src/fused_kernels.rs, crates/smid-runtime/src/engine.rs, crates/smid-component-tests/src/l1.rs, crates/smid-cli/src/main.rs, campaigns/l1-real.yaml]

## Change

Extend the opt-in MatMul-to-unary fusion path to the production
`f32 activation x bf16 weight -> f32 output` precision layout. Tile-aligned
projections now keep the existing WMMA tensor-core implementation and apply
SiLU/GELU-style epilogues directly to accumulator fragments before their sole
global store; unaligned shapes retain a typed scalar bf16 fallback.

Add per-engine WMMA and fused-launch counters. Strict L1 now requires those
counters to prove the intended kernels actually launched rather than accepting
a compiled symbol followed by a correct-but-slower per-node fallback. Add the
fused bf16 decode case to the paid L1 suite and tensor-core component tag.

## Why

Production campaigns enable bf16 projection weights, bf16 activation tiles,
device activations, and MatMul fusion together. Promoted weights live only in
the typed bf16 device map, while fused dispatch previously consulted only the
f32 map, so the advertised fusion silently declined for the dominant promoted
projection family and paid verification could not detect that fallback.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 475 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Eight focused CUDA fusion-codegen tests pass, including aligned WMMA and
  unaligned typed-bf16 emission.
- The paid L1 suite now contains 18 cases; `kernel:matmul-tensorcore` selects
  both standalone and fused WMMA coverage.
- CUDA execution remains pending a fresh explicitly approved paid run.

## Next

Commit and push the validated slice, build and upload its immutable release,
and run read-only exact-tag storage/Vast preflight. Do not provision paid
compute without fresh operator approval.
