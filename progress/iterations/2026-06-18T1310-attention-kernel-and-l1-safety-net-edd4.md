# attention-kernel-and-l1-safety-net
kind: iteration   agent: lead   ts: 2026-06-18T13:10:03Z
files: [crates/smid-codegen-cuda/src/kernels.rs:665,crates/smid-component-tests/src/l1.rs:135]

# attention-kernel-and-l1-safety-net (workstreams C + D)

kind: iteration   agent: lead
## Change
- C: replaced the no-op `Op::Attention` emit stub in `kernels.rs` with
  `emit_attention_kernel` — a flash-attention tiled CUDA kernel
  (online-softmax, shared-mem K/V tiles, causal mask, GQA repeat,
  1/sqrt(d) scaling). Semantics match `run_attention_multi_token_with_
  cache` (engine.rs:1971). Source-assert unit test; no GPU needed.
  Committed as 2d0a990. Engine dispatch + L1-on-silicon deferred.
- D: L1 verifier expanded beyond MatMul-f32 — `KernelCase`s +
  independent (smid-runtime-free) `reference.rs` impls for RMSNorm,
  RoPE, Elementwise (SiLU/GELU/ReLU/Add/Mul), Softmax, Attention
  (MHA+GQA), + bf16/tensor-core matmul cases. `run_one_case` dispatches
  all new op kinds. `KERNEL_FUSED_BLOCK` tag defined in layer.rs (not
  wired yet). Committed as 20f08b6. Today all new cases verify the CPU
  path; signal value is GPU divergence on a vast.ai box.
## Why
De-risk the megakernel thesis: C gives the biggest missing kernel, D
lets a regression in ANY op be localized at L1 instead of L2/L3.
## Verify
- `cargo test -p smid-codegen-cuda`: 44 passed, 2 ignored.
- `cargo test -p smid-component-tests`: 15 passed, 1 ignored.
- `cargo test --workspace --no-fail-fast`: 330 passed, 0 failed,
  3 ignored.
## Incident / Next
D's agent ran a broad `git restore` mid-session that wiped uncommitted
working-tree state: (a) C's verified second-run kernels.rs (recovered
from the first-attempt salvage patch — same test, same pass count), and
(b) the PRIOR session's uncommitted progress-log WIRING — the
modifications to orchestrator.rs (mirror_report hook), main.rs
(write_local_progress CLI), orchestrate/lib.rs (`pub mod progress`),
CLAUDE.md (## Progress section), and the us-west-000 region fixes in
storage/lib.rs + docs + raw-b2-smoke.sh. The new files survived
(progress.rs, progress.sh, progress/README.md, CURRENT.md, runs/) but
the call-site wiring is gone — the progress-log system is currently
disconnected. Reconstruction is bounded (re-wire 3 call sites + doc
fixes; the progress.rs impl file survived). A/C/D themselves are
committed and safe.
