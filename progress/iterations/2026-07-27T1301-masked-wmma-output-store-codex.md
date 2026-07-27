# masked-wmma-output-store
kind: iteration   agent: codex   ts: 2026-07-27T13:01:00Z
git_sha: 2905f12
files: [crates/smid-codegen-cuda/src/emitter.rs, crates/smid-codegen-cuda/src/fused_kernels.rs, crates/smid-codegen-cuda/src/kernels.rs, crates/smid-runtime/src/engine.rs]

## Change

Make regular and fused BF16 WMMA kernels store partial output tiles directly
into exact-size logical outputs. Each one-warp kernel stages its 16x16
accumulator in shared memory, then cooperatively commits only rows below the
runtime M bound.

Remove padded output allocation and post-launch D2D trimming from both runtime
paths. For decode M=1, the regular path avoids two redundant device allocations
and one D2D copy per promoted projection; the fused path avoids one redundant
allocation and one D2D copy. Qwen2.5-7B promotes roughly 197 projections per
token, making allocation/copy removal material even though tensor-core
arithmetic still executes a complete tile.

## Verify

- Codegen regressions require shared accumulator tiles, bounds-masked logical
  stores, and absence of the former direct padded WMMA store.
- The strengthened emitted-module test contains both `smid_kernel_2_tc` and
  fused `smid_fused_2` BF16 WMMA paths.
- That exact generated source compiled warning-free with CUDA 12.6 nvcc and
  `-Werror all-warnings` for both `sm_80` and `sm_90`; both symbols are present
  in both PTX files.
- Focused suites passed all 60 CUDA-codegen and 92 runtime tests.
- Full workspace tests passed, including the pre-existing single ignored
  component test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.
- No paid instance was provisioned.

## Next

Build, upload, and pin the refreshed release; repeat the 13-case local kernel
slice and read-only L1 preflight. With fresh explicit approval, measure decode
on H100/H200 and attribute the change with allocator/D2D telemetry or an
Nsight trace before tightening a performance gate.
