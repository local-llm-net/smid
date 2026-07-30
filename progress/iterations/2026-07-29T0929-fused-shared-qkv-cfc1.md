# fused-shared-qkv
kind: iteration   agent: codex   ts: 2026-07-29T09:29:32Z
files: [crates/smid-codegen-cuda/src/fused_kernels.rs:214,crates/smid-codegen-cuda/src/fusion.rs:96,crates/smid-runtime/src/engine.rs:2167,crates/smid-component-tests/src/l1.rs:740,crates/smid-cli/src/main.rs:2170,docs/development/progress-analysis.md:157]

## Change

Made unbiased shared-activation Q/K/V projection fusion executable end to end. The planner now recognizes real decoder topology where Q/K/V share an intermediate RMSNorm output, caps parallel groups at exactly three MatMuls, and keeps downstream consumers separate. Exact BF16-weight CUDA emits one multi-output ABI with separate Q/K/V weights and outputs, a decode warp-GEMV symbol, and a tiled-prefill symbol over one logical concatenated output axis. Runtime registers and dispatches the matching symbol, allocates all three outputs, and exposes static-plan plus successful-launch telemetry and a fail-closed benchmark acceptance guard.

## Verify

- Llama, Mistral, Qwen, and Gemma synthetic unbiased lowering retains adjacent shared-input Q/K/V; a real two-layer Llama pipeline exposes one executable group per layer. Biased production Qwen retains its existing MatMul-to-Bias path.
- Planner regressions cover intermediate-produced shared inputs, exactly-three capping, and separation of projection consumers.
- Paid L1 grows 32 to 34 cases with exact BF16 decode and prefill Q/K/V graphs. Their three outputs feed a downstream sum, so every projection is numerically observable; local exact-BF16 reference coverage passes 31/31.
- Strict L1 now requires all three typed BF16 weights and per-node GEMV companions plus growth of the dedicated fused-parallel launch counter.
- Generated source containing unequal-width Q/K/V compiled for sm_80 with CUDA 12.6 NVCC.
- Full workspace tests pass; smid-codegen-cuda passes 78/78 and smid-runtime 107/107. Warning-as-error workspace clippy, formatting, and diff hygiene pass.
- One fused Q/K/V dispatch removes two launches per layer: 64 launches per generated token for a 32-layer unbiased model. It does not claim intermediate-traffic elimination because all three outputs remain live.

## Next

Commit and push this implementation checkpoint, publish and pin a portable artifact, and perform a no-spend storage/Vast preflight. Keep production fusion disabled until the expanded 34-case strict GPU matrix is run under separately authorized paid compute.
