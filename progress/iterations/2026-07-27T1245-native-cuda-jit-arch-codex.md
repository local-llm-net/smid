# native-cuda-jit-arch
kind: iteration   agent: codex   ts: 2026-07-27T12:45:11Z
git_sha: c7ce702
files: [crates/smid-runtime/src/engine.rs, crates/smid-runtime/src/server.rs, crates/smid-codegen-cuda/src/emitter.rs, docs/development/progress-analysis.md]

## Change

Replace the production weighted CUDA JIT's hardcoded `sm_80` target with the
active device's native compute capability: `sm_80` for A100, `sm_89` for L40S,
and `sm_90` for H100/H200. Two-digit compute majors are preserved (`10.0`
becomes `sm_100`).

Keep `SMID_ARCH` as an explicit lower-architecture compatibility override, but
validate its canonical `sm_<digits>` form and reject an override newer than the
active device. Fail before source emission when BF16 promotion selects a
pre-Ampere architecture. Reuse the device handle opened for capability
detection instead of initializing CUDA twice.

Store the compiled architecture on `Engine`, publish it as `cuda_arch` in
health, and log whether an override was present. Strengthen the emitted-module
regression with an aligned BF16 WMMA companion kernel alongside RoPE, batched
decode attention, ragged-prefill attention, and all KV append helpers.

## Verify

- Selector regressions cover native `sm_80`, `sm_89`, `sm_90`, and `sm_100`.
- Lower/equal overrides succeed; malformed, pre-`sm_50`, and upward overrides
  fail closed.
- BF16 promotion accepts Ampere/Hopper and rejects pre-Ampere targets.
- The exact strengthened emitted source compiled under CUDA 12.6 nvcc for both
  `sm_80` and `sm_90` with `-Werror all-warnings`; both PTX files contain the
  `smid_kernel_2_tc` WMMA symbol.
- Full workspace tests passed, including all 92 runtime tests and the
  pre-existing single ignored component test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.

## Next

Build, upload, and pin the refreshed release; repeat the 13-case local kernel
slice and read-only L1 preflight. With fresh explicit approval, the next
H100/H200 serve or benchmark run can verify `/health.cuda_arch == "sm_90"` and
compare native-Hopper throughput against the prior Ampere-targeted path.
