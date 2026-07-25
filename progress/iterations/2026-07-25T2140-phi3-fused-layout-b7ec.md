# phi3-fused-layout
kind: iteration   agent: codex   ts: 2026-07-25T21:40:41Z
git_sha: b7ec2f9
files: [crates/smid-ir/src/ops.rs,crates/smid-ir/src/archive.rs,crates/smid-ingest/src/ir_builder.rs,crates/smid-algorithms/src/algorithm.rs,crates/smid-algorithms/src/op_kind.rs,crates/smid-algorithms/src/stubs.rs,crates/smid-algorithms/src/cost_model.rs,crates/smid-algorithms/src/lib.rs,crates/smid-runtime/src/engine.rs,crates/smid-codegen-cuda/src/kernels.rs,crates/smid-codegen-cpu/src/kernels.rs,crates/smid-codegen-cpu/src/apple.rs,docs/03-ingestion.md,docs/development/progress-analysis.md,docs/roadmap/phase-2-approximation.md]

## Change

- Added schema-v6 `Op::LastDimSlice`, preserving leading decode/prefill rows
  while selecting a contiguous final-dimension range.
- Phi-3 now lowers one fused `qkv_proj` and slices exact Q/K/V dimensions for
  GQA attention.
- Phi-3 MLP now lowers one fused `gate_up_proj`, slices gate/up, applies
  `SiLU(gate) * up`, and consumes the real `down_proj`.
- Added exact selection plus CPU, AMX/AVX-512/SVE2/Apple, and CUDA execution.
- Validates fused QKV, gate-up, and down-projection element counts against the
  config before graph construction.
- Restricts the route to real `model_type=phi3`; older `phi` layouts and
  LongRoPE configs fail closed instead of using incompatible semantics.

## Why

Phi-3 checkpoints do not expose separate Q/K/V or gate/up weights. The old
nominal Phi route referenced nonexistent `fc1`/`fc2` and separate attention
weights. The executable graph now matches Phi-3's actual fused tensor layout
without duplicating checkpoint weights.

## Verify

- A one-layer GQA Phi-3 fixture with QKV `[128,64]`, gate-up `[256,64]`, and
  down `[64,128]` validates and produces SSA-correct IR.
- The graph contains five exact slices: Q/K/V and gate/up.
- Two-row slice reference preserves row boundaries; generated CUDA uses the
  same row/input-dimension/offset mapping.
- LongRoPE fixture fails with an explicit unsupported-config error.
- `cargo check --workspace --all-targets`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test --workspace --all-features` — 397 passed, 0 failed, 1 ignored
- `cargo fmt --all -- --check`
- `git diff --check`

No instance was provisioned and no provider or object-storage state was mutated.

## Compatibility

`Op::LastDimSlice` bumps IR schema v5 to v6. Bucket artifacts from all earlier
schema versions require recompilation before runtime or GPU validation.

## Next

Implement Gemma 2's alternating local/global attention, logit soft-capping, and
family-specific normalization/scaling. Then fuse Qwen BiasAdd and Phi slices
into producer kernels to eliminate per-layer launch overhead, rebuild
schema-current artifacts, and run checkpoint-level parity before paid L4.
