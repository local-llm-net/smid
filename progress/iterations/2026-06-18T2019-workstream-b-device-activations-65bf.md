# workstream-b-device-activations
kind: iteration   agent: claude-lead   ts: 2026-06-18T20:19:13Z
files: [crates/smid-runtime/src/engine.rs:49]

## Change
Workstream B: device-resident activations, gated behind SMID_DEVICE_ACTIVATIONS=1.
- Activation enum (Host(Vec<f32>) | Device(Arc<CudaSlice<f32>>)) replaces the
  engine's HashMap<TensorId, Vec<f32>>; lazy host_view/device_arc/host_vec/
  into_host_vec helpers sync only at CPU boundaries (Gather, Argmax, returned
  logits, observer). No-op observers pay zero dtoh.
- GPU dispatch arms for Norm/Softmax/Elementwise/RoPE/Attention consume
  &Activation and produce Activation; launch dims computed inline from
  runtime shape (fixes the dormant launch_dims_for `_` arm that only worked
  for MatMul). exec_matmul/exec_weighted_matmul_dev/exec_constant_folded_matmul
  take &Activation -> Activation; finish_dev_matmul centralizes residency.
- DeviceKvCache: pre-allocates per-layer device K/V (capacity from RoPE
  max_position_embeddings), appends via fixed-name smid_kvwrite helper;
  exec_attention_dev launches emit_attention_kernel with seq_len=past+rows,
  past_len=past, matching run_attention_multi_token_with_cache. Threaded via
  RequestKvCache.device (lazily created, None flag-off).
- Codegen: emit_norm_kernel rewritten to pure RMSNorm (was LayerNorm —
  diverged from run_rms_norm_cpu); new emit_kvwrite_helper (device->device
  copy-at-offset, fixed name smid_kvwrite).
- Observer signature: run_module_inner/run_module_with_observer now
  FnMut(NodeId, &str, &Activation); logits-capture entry points dtoh via
  host_vec; L2 fingerprint capture dtohs via new Engine::cuda_dev() accessor.
## Why
smid's thesis is a fused megakernel where attention+MLP+norms+residuals never
round-trip activations through HBM. The engine defeated that: every GPU matmul
htod'd on entry and dtoh'd on exit, and Norm/Elementwise/RoPE/Softmax/Attention
ran CPU on host slices — device->host->CPU->host->device between consecutive
GPU matmuls. B keeps the chain device-resident, the lever that makes fused
matmul+epilogue a net win and unblocks the held (MatMul, Elementwise) fusion
rule. Flag-gated so the validated CPU baseline stays the default (mirrors
SMID_BF16_MATMUL); no GPU locally, so the flag-on path is validated by the
L1 component-tests harness on vast.ai as a follow-up.
## Verify
cargo test --workspace --no-fail-fast -> 338 passed, 0 failed (336 baseline
+ 2 new codegen unit tests: norm-is-pure-rmsnorm, kvwrite-fixed-name). Flag
OFF path bit-identical (every activation Host, host_view = free borrow).
cargo clippy -p smid-runtime --all-targets: engine.rs warnings identical to
main baseline (zero new). No GPU locally — flag-on GPU correctness is the
follow-up.
Commit: 184f052.
## Next
Run L1 component-tests with SMID_DEVICE_ACTIVATIONS=1 on a CUDA spot box via
`smid component-tests kernels --upload-on-failure`. Known risk: GPU
rsqrtf/expf/tanhf may exceed the 1e-5 RMSNorm/Elementwise/RoPE tolerance — bump
to ~5e-5 only if a GPU run shows a miss, not pre-emptively. Then re-enable
the (MatMul, Elementwise) fusion rule + GPU-launch smid_fused_<head> (held
since fusion.rs:188; needs B landed + reconciling emit_fused_matmul_inline W
indexing to HF (n,k) W^T).
