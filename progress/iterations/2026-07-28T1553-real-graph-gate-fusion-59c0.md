# real-graph-gate-fusion
kind: iteration   agent: codex   ts: 2026-07-28T15:53:06Z
files: [crates/smid-ingest/src/ir_builder.rs:1733,crates/smid-codegen-cuda/src/fusion.rs:139,crates/smid-cli/tests/e2e.rs:13,docs/development/progress-analysis.md:157]

## Change
Reordered the independent dense-MLP up projection after the gate activation for Llama, Mistral, Qwen, and Gemma-family lowering. This makes gate_proj immediately adjacent to SiLU/GELU so the exact fused BF16 epilogue exists in real model graphs. Tightened parallel fusion to all-MatMul groups, preventing an independent projection from being appended after a pointwise epilogue into a mixed group the runtime cannot execute.

## Verify
- Four-family ingest regression proves gate projection adjacency, activation dependency, and valid SSA.
- Fusion regression proves gate_proj+activation remains a two-node executable group while up_proj and Mul remain safe fallbacks; all fusion tests passed 10/10.
- Two-layer real Llama pipeline proves exactly one executable gate epilogue group per layer and passes ingest, selection, CPU/GPU codegen, and archive round-trip.
- Exact emitted BF16 fused source compiled for sm_80 under CUDA 12.6.
- Full workspace tests passed; smid-runtime passed 105/105 and smid-codegen-cuda passed 71/71.
- cargo clippy --workspace --all-targets -- -D warnings, cargo fmt --check, and git diff --check passed.
- At Qwen2.5-7B decode dimensions, validated fusion would remove 28 kernel launches and 4,243,456 bytes (4.05 MiB) of intermediate write/read traffic per generated token.
- Reclaimed 12.2 GiB and 16,367 development-cache files after validation.

## Next
Commit and push this real-graph fusion reachability checkpoint, then publish and pin its portable binary. Production fusion flags remain off until strict live GPU L1 validation.
