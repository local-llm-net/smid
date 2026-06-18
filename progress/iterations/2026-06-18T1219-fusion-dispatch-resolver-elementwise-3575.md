# fusion-dispatch-resolver-elementwise
kind: iteration   agent: lead   ts: 2026-06-18T12:19:56Z
files: [crates/smid-codegen-cuda/src/fusion.rs:164,crates/smid-runtime/src/engine.rs:33,crates/smid-runtime/src/engine.rs:315]

# fusion-dispatch-resolver-elementwise (task #63, first slice)

kind: iteration   agent: lead
## Change
- `fusion::can_fuse_edge` now ENABLES `(Elementwise, Elementwise)` and
  explicitly HOLDS `(MatMul, Elementwise)`. The hold is load-bearing:
  the emitter is group-based — a multi-node group emits ONLY
  `smid_fused_<head>` and drops the per-node `smid_kernel_<id>` for
  folded nodes, so matmul→elem would pull the gate/up projections into a
  fused group and steal their GPU symbols → silent GPU→CPU regression.
- Engine-side `smid_fused_<id>` resolver (the #63 engine-API change):
  new pure `build_fusion_index(module) -> FusionIndex` (groups +
  node→head map + multi_node_heads) + `FusionIndex` struct.
  `compile_cuda_with_weights` now registers every `smid_fused_<head>`
  symbol into the `load_ptx` kernel-name list, making them resolvable
  via `dev.get_func`.
- Un-`#[ignore]`'d `elementwise_chain_fuses` +
  `emit_elementwise_chain_fused_kernel`; updated the 2 matmul→elem test
  ignore messages with the symbol-steal rationale; removed the now-
  incorrect `fusion_off_yields_singleton_groups`.
## Why
The approved scale-up asked for the #63 fusion-dispatch unlock. The
full GPU-launch payoff (matmul+epilogue in one kernel, no HBM
round-trip) is coupled to device-resident activations (workstream B):
with host-resident `Vec<f32>` activations a pure-elementwise GPU kernel
is a net loss (htod+dtoh for a chain the CPU already holds), and
matmul→elem regresses GPU matmuls without the fused launch. So this
slice lands the resolver infrastructure + the one safe edge
(elementwise, which steals no GPU symbol) and stages the rest.
## Verify
- `cargo test -p smid-codegen-cuda` → 43 passed, 2 ignored (the held
  matmul→elem tests).
- `cargo test --workspace --no-fail-fast` → 329 passed, 0 failed,
  3 ignored (was 326; +2 un-ignored elem tests, +2 new
  build_fusion_index tests, −1 removed obsolete singleton test).
- New unit tests `build_fusion_index_groups_elementwise_chain` +
  `_singleton_for_unrelated_nodes` (pure, no GPU).
## Next
- Workstream B (device-resident activations): keep intermediates as
  `CudaSlice` across matmul→elem so the fused kernel launch is a net
  win, then flip `(MatMul, Elementwise)` + un-ignore its 2 tests +
  add the fused matmul+epilogue GPU launch (fixed-arity
  `(input, output, weight, m, k, n)`).
- C (GPU attention kernel) + D (L1 safety-net expansion) were
  launched in parallel but both hit a model session usage limit
  (HTTP 429) mid-run. Partial edits salvaged to
  /tmp/smid-agent-salvage/{C-attention-kernel,D-reference}.patch and
  reverted from the tree. Re-run both once budget allows.
