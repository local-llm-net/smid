# mistral-window-execution
kind: iteration   agent: codex   ts: 2026-07-25T21:24:58Z
git_sha: c685580
files: [crates/smid-ir/src/ops.rs,crates/smid-ir/src/archive.rs,crates/smid-ingest/src/ir_builder.rs,crates/smid-runtime/src/engine.rs,crates/smid-codegen-cuda/src/kernels.rs,crates/smid-codegen-cuda/src/cublaslt.rs,crates/smid-component-tests/src/l1.rs,docs/03-ingestion.md,docs/development/progress-analysis.md,docs/roadmap/phase-1-exact-spec.md]

## Change

- Added an explicit attention window to schema-v4 IR and emit it only for
  Mistral's uniform sliding-window policy.
- Enforced the local causal boundary in CPU decode and multi-token prefill.
- Enforced the same boundary in single-request and continuously batched CUDA
  generation; the K/V tile scan now starts at the visible-window boundary.
- Added semantic decode/prefill tests, architecture-routing tests, and CUDA
  structure tests for the bounded scan.
- Replaced overstated family-support documentation with an executable coverage
  matrix that identifies the remaining Phi, Gemma, DeepSeek, and Mixtral work.
- Fixed an all-feature cuBLASLt warning found by the stricter validation gate.

## Why

Mistral's `sliding_window` was parsed from `config.json` but discarded before
execution. That made Mistral semantics wrong beyond the configured window and
made attention reads/compute grow with total context. The executable path now
visits at most `window_size` positions per query while retaining full KV history
for future mixed global/local policies.

## Verify

- Sliding-window decode values `[1, 3, 5]` with window 2 produce `[1, 2, 4]`.
- Multi-token prefill produces the same causal, bounded result.
- Generated CUDA contains `first = allowed - 4096` and starts both direct and
  batched tile loops at `first`.
- `cargo check --workspace --all-targets`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test --workspace --all-features` — 388 passed, 0 failed, 1 ignored
- `cargo fmt --all -- --check`
- `git diff --check`

No instance was provisioned and no provider or object-storage state was mutated.

## Compatibility

Adding `Attention.window_size` bumps the IR schema from v3 to v4. Existing v3
`.smid` artifacts fail closed with an actionable version mismatch and must be
recompiled before the next L4 run. The existing Qwen campaign artifact in
`smid-test` is therefore not valid for a newly built runtime.

## Next

Fail closed on unsupported/ambiguous model types instead of silently compiling
them as Llama, then add checkpoint-layout validation for Phi-3 fused QKV and
Gemma 2 alternating local/global attention. Rebuild schema-v4 campaign artifacts
before any explicitly approved paid GPU run.
