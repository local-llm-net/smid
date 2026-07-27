# fused-matmul-bias
kind: iteration   agent: codex   ts: 2026-07-27T13:42:11Z
git_sha: 62d8733
files: [crates/smid-codegen-cuda/src/emitter.rs, crates/smid-codegen-cuda/src/fused_kernels.rs, crates/smid-codegen-cuda/src/fusion.rs, crates/smid-runtime/src/engine.rs]

## Change

Fuse a weighted MatMul followed by learned BiasAdd into one executable CUDA
kernel. This targets Qwen-family attention projections, where Q, K, and V each
carry a learned bias: up to three launches per decoder layer, or 84 standalone
BiasAdd launches per forward for the 28-layer Qwen2.5-7B configuration.

The BF16 path preserves WMMA accumulation and adds the column bias while
committing the shared-memory accumulator tile through the existing masked
logical store. The f32 path adds bias in the scalar matmul epilogue. Both use
the already-resident per-node bias buffer, allocate only the final output, and
retain emitted per-node MatMul and BiasAdd kernels as exact fallbacks when
fusion is disabled, a resource is absent, or the group is incompatible.

Extend fusion topology, generic fused-kernel argument generation, runtime
typed launch ABIs, and the exact emitted-module regression for both BF16 and
f32 MatMul+Bias symbols.

## Verify

- Fusion regressions identify MatMul+Bias as one group with only the biased
  tensor exposed, while unrelated groups retain their previous behavior.
- BF16 codegen regression requires a typed weight, learned-bias pointer,
  WMMA accumulation, masked tile store, and column-bias addition.
- f32 codegen regression requires column-bias application in the matmul
  epilogue and a single final output store.
- The exact strengthened module contains BF16 `smid_fused_4` and f32
  `smid_fused_6`; CUDA 12.6 nvcc compiled it warning-free with
  `-Werror all-warnings` for both `sm_80` and `sm_90`, and both PTX files
  contain both symbols.
- Full workspace tests passed, including all 63 CUDA-codegen tests, all 95
  runtime tests, and the pre-existing single ignored component test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.
- Operationally, the exhausted local disk was restored by deleting only the
  52 GiB regenerable `target/debug` cache. Sources, release binary/cache,
  journals, credentials, and uploaded artifacts were preserved; Cargo rebuilt
  the required debug outputs during this gate.
- No paid instance was provisioned.

## Next

Build, upload, and pin the refreshed release, repeat the strict local slice,
and run read-only L1 preflight. With fresh explicit approval, validate a
Qwen-family serve lane and require the fused first-fire log plus correct output
before attributing the expected launch-count reduction.
