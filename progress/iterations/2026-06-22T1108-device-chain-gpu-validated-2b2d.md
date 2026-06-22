# device-chain-gpu-validated
kind: iteration   agent: claude   ts: 2026-06-22T11:08:17Z
run_id: 4186726e-db3f-4df8-afb8-29729625465f
git_sha: 36243cc

## Change

GPU-validated the full workstream-B device-resident chain across every
op kind, and fixed the one dormant device-arm bug the expanded suite
surfaced.

1. Expanded cmd_component_tests_kernels from 4 f32 MatMul cases to 10:
   + RMSNorm, RoPE, Elementwise SiLU+GELU, Softmax, Attention MHA.
   The constructors existed but were never wired into the CLI suite, so
   only MatMul had been GPU-validated. (36243cc)
2. Fixed the GPU RMSNorm kernel reduction: sum_sq was a per-thread
   local with no cross-thread combine, and with block_dim=(norm_size,1,1)
   thread 0 held only v[0]^2 -- inv_rms from a single element, a ~2.5x
   scale error (smid == ref * sqrt(S/v0^2)). Thread 0 now does the full
   single-thread sum the comment already promised. +regression test.
   (284ec95)

## Why

Run e3b9ef38 (expanded suite, first try) failed exactly one case --
rmsnorm-gamma-4x8-seed10, max_abs=3.035e1, max_rel=9.98e0. The constant
rel_diff across samples (smid = ref * 2.5516) pinned it to a scalar
inv_rms error, not a tolerance miss; numeric replay against the
captured reproducer input confirmed the single-element-sum_sq bug. The
other 9 cases (MatMul x4, RoPE, SiLU, GELU, Softmax, Attention)
PASSED on GPU at their existing tolerances -- no transcendental bump
needed (rsqrtf/sinf/cosf/expf/tanhf all within 1e-5).

## Verify

- L1 run 4186726e, $0.0078: onstart.log shows all 10 cases
  engine target=Cuda kernels_loaded=1, total=10 passed=10 failed=0,
  honest success (fail_capture rc=0 ok_marker_already_written=1).
  RMSNorm now green on the device path; Attention exercises the
  flash-attention kernel + device K/V cache (smid_kvwrite append).
- Local gate: cargo test --workspace --no-fail-fast all green;
  smid-codegen-cuda 49 tests incl. the new norm reduction regression.
  Flag-off baseline bit-identical (the fix is GPU-only).

## Next

Re-enable the held (MatMul, Elementwise) fusion rule + GPU-launch
smid_fused_<head> -- B's device-resident activations are now
GPU-validated across all op kinds, which is the prerequisite. Needs
reconciling emit_fused_matmul_inline W indexing to HF (n,k) W^T
(fused_kernels.rs:283-331) and an L1 case that exercises a fused
MatMul+Elementwise node on GPU. Rotate the vast.ai token + B2
application key (still exposed in a prior session transcript).
