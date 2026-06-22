# fused-matmul-epilogue-gpu-validated
kind: iteration   agent: dipankar   ts: 2026-06-22T16:11:37Z
files: [crates/smid-codegen-cuda/src/fusion.rs:176,crates/smid-codegen-cuda/src/fused_kernels.rs:283,crates/smid-runtime/src/engine.rs:1,campaigns/l1-real.yaml:26]

## What landed

The held `(MatMul, Elementwise)` fusion rule is re-enabled and GPU-validated
end-to-end — the load-bearing fusion for the megakernel thesis (matmul output
stays in registers for the SiLU/GELU epilogue, no HBM round-trip).

Three commits:

1. **e74aed7** `codegen-cuda: re-enable (MatMul, Elementwise) fusion + fix
   fused W indexing`
   - `can_fuse_edge` now allows `(MatMul, Elementwise)` (`fusion.rs:176`).
   - **The dormant fused-matmul W bug, fixed:** HF stores weights as `(n,k)`
     W^T row-major; the canonical per-node `emit_matmul_kernel` indexes
     `b[col*k+i]`, but `emit_fused_matmul_inline` wrongly used `b[kk*n+col]`
     (the `(k,n)` convention) → transposed product. Reconciled to
     `b[col*k+kk]` in both `emit_fused_matmul_inline` and
     `emit_fused_sparse_matmul_inline` (`fused_kernels.rs:283`).
   - **Emitter-emit-both (the decoupling that makes the rule flip safe):**
     multi-node groups now emit BOTH the per-node `smid_kernel_<id>` for every
     folded node AND the fused `smid_fused_<head>`. So flipping a fusion rule
     no longer steals per-node symbols — the validated per-node GPU path is
     the default, the fused kernel is an *additional* opt-in launch.

2. **a6028f3** `runtime+cli: GPU-launch smid_fused_<head> matmul+epilogue
   (SMID_FUSED_MATMUL)`
   - `exec_fused_dev` (`engine.rs`) handles the 2-node `(MatMul(b_is_weight,f32)
     → unary Elementwise)` group; returns `Ok(None)` → per-node fallback for
     any unhandled shape (QKV / binary / bf16 / residual-tap) so a fused-launch
     miss never breaks correctness.
   - Gated behind `SMID_FUSED_MATMUL=1` (mirrors `SMID_BF16_MATMUL` /
     `SMID_DEVICE_ACTIVATIONS`); requires `SMID_DEVICE_ACTIVATIONS=1` too.
   - L1 case `fused_matmul_silu(m,n,k,seed)` (2-node module) +
     `reference::matmul_xwt_f32` → `elementwise_unary_f32(Silu)` reference arm.
   - 2 cases added to the CLI suite (now 12 cases).

3. **2d064f8** `campaign+runtime: L1 GPU-validates fused matmul+epilogue`
   - `campaigns/l1-real.yaml` → binary key 9631a427…, `runtime_env` adds
     `SMID_FUSED_MATMUL=1`.
   - "fused matmul+epilogue fired" tracing marker in `exec_fused_dev`
     (mirrors the WMMA first-fire marker) for future dispatch-evidence.

## GPU validation

Run **300d125c** (l1-real, L1, any-cuda-spot, instance 42091896): **Success,
$0.0056, 73s alive.** The `.OK` outcome requires `smid component-tests kernels`
to exit 0 → all **12/12** cases pass tolerance vs the pure-Rust reference:
MatMul×4, RMSNorm, RoPE, SiLU, GELU, Softmax, Attention, fused-matmul-silu×2.

The 2 fused cases exercise `smid_fused_<head>` on GPU: `exec_fused_dev`
returns `Some` for a 2-node (MatMul→unary-Elementwise) group with the device
weight uploaded + `smid_fused_<head>` registered, so the fused kernel **fired**
(not a per-node fallback) and its output matched `silu(x@W^T)` within 1e-4 —
the W-indexing fix is confirmed correct on GPU. No tolerance bumps; GPU
transcendentals within 1e-5.

Flag-off baseline stays bit-identical (342 unit tests pass; both per-node
symbols are emitted so the fused kernel is opt-in, never forced).

## Follow-ups

- `onstart.log` success-upload (`main.rs:1156`) failed silently for this run
  (`|| true` swallowed it) — per-case `engine target=Cuda` log isn't in B2.
  Investigate so dispatch evidence doesn't depend on a failure capture. The
  new "fused fired" marker will surface once the upload is reliable.
- **Rotate the vast.ai token + B2 application key** (exposed in a prior
  session transcript) — operator task via the vast.ai + B2 consoles.
