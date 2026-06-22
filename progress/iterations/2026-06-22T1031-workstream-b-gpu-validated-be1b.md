# workstream-b-gpu-validated
kind: iteration   agent: claude   ts: 2026-06-22T10:31:24Z
run_id: 2e8d204f-3908-42b5-9189-ad649edcf703
git_sha: 08da02a

## Change

GPU-validated the workstream-B device-resident activations matmul path
on a real CUDA box and committed the four fixes the follow-up surfaced:

1. emit_and_compile_with_target (the Engine::compile / compile_cuda
   auto-detect path) now emits the smid_kvwrite helper kernel -- it
   listed smid_kvwrite in kernel_names for dev.load_ptx but never
   emitted it, so every case errored with CUDA_ERROR_NOT_FOUND.
   + regression test. (7dc287e)
2. onstart script honest-failure reporting: fail_capture now takes the
   real rc as $1; nonzero layer-command rc exits before .OK; the
   smid --version health-check fails loudly on a glibc/arch mismatch
   instead of || true. (7199bd4)
3. Dockerfile.build -> rust:1.85-bullseye (glibc 2.31) so the one
   binary runs on ubuntu22.04/24.04/bookworm; campaign points at the
   portable binary (c78b8329) + ubuntu22.04. (8126a62)

## Why

Run 1 "Success" was a false success (glibc 2.39 native binary masked by
|| true). Run 2 failed with CUDA_ERROR_NOT_FOUND (kvwrite missing on the
Engine::compile codegen path -- the captured reproducer's
max_abs_error: null = f64::INFINITY = engine-error, not a numeric miss).
Run 3 0-markered on ubuntu24.04 boot. Each was a distinct defect; all
four fixes were needed for one honest green run.

## Verify

- L1 component-tests kernels on a CUDA spot box, run 2e8d204f, $0.0183:
  onstart.log shows "runtime_env applied: SMID_DEVICE_ACTIVATIONS=1",
  all 4 MatMul cases "engine target=Cuda kernels_loaded=1",
  "total=4 passed=4 failed=0", "fail_capture rc=0
  ok_marker_already_written=1" (honest success path). No tolerance bump
  needed -- matmul does not exercise GPU transcendentals.
- Local gate: cargo test --workspace --no-fail-fast all green (flag-off
  baseline bit-identical); clippy clean on touched crates
  (smid-codegen-cuda, smid-cli). Pre-existing clippy errors in
  untouched crates (smid-codegen-cpu test erasing_op, smid-dispatcher
  missing-doc) are out of scope.

## Next

Expand the L1 component-tests CLI suite beyond the 4 f32 MatMul cases to
cover RMSNorm / Elementwise / RoPE / Softmax / Attention device arms --
the constructors exist but cmd_component_tests_kernels does not run
them, so only matmul is GPU-validated today. This is where GPU
rsqrtf / expf / tanhf get exercised; bump the 1e-5 tolerance to ~5e-5
ONLY if a GPU run shows a miss (not pre-emptively). Then re-enable the
held (MatMul, Elementwise) fusion rule + GPU-launch smid_fused_<head>
(reconcile emit_fused_matmul_inline W indexing to HF (n,k) W^T,
fused_kernels.rs:283-331). Rotate the vast.ai token + B2 application
key (exposed in the prior session transcript).
