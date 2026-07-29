# fused-projection-residual-add
kind: iteration   agent: codex   ts: 2026-07-29T00:19:29Z
files: [crates/smid-codegen-cuda/src/fusion.rs:210,crates/smid-codegen-cuda/src/fused_kernels.rs:441,crates/smid-runtime/src/engine.rs:1835,crates/smid-component-tests/src/l1.rs:716,crates/smid-ingest/src/ir_builder.rs:3264,docs/development/progress-analysis.md:157]

## Change

Extended the validated two-input fused MatMul epilogue ABI from gated multiplication to residual addition. Exact BF16 WMMA, decode-GEMV, and tiled-prefill kernels now add an arbitrary external residual at the projection sole logical output store; the generic F32 emitter and runtime launch ABI use the same input ordering. Learned BiasAdd retains its distinct typed resource path.

## Verify

- Fusion regressions prove binary Add and Mul form executable two-input groups while mismatched learned bias remains separate.
- Exact emitter regressions assert logical row/column indexing for Add in all three BF16 variants; the generated gate, up-Mul, and residual-Add module compiled for sm_80 with CUDA 12.6 NVCC.
- Llama/Mistral/Qwen topology exposes adjacent o_proj→residual and down_proj→residual boundaries. Gemma 2/3 correctly exposes none because post-normalization is a real intervening dependency.
- Real two-layer Llama pipeline proves four executable projection epilogues per layer.
- Paid L1 grew 30→32 with exact residual Add at M=1/M=16; expanded local reference suite passed 29/29.
- Full workspace tests passed; smid-codegen-cuda 74/74 and smid-runtime 106/106. Warning-as-error clippy, formatting, and diff hygiene passed.
- Across 28 Qwen2.5-7B layers, gate activation, up multiplication, and two residual epilogues remove 112 launches and 10,092,544 bytes (9.63 MiB) of intermediate traffic per generated token when validated and enabled.

## Next

Commit and push this exact residual-fusion checkpoint, then publish and pin a portable artifact with no-spend preflight. Keep production fusion flags off until strict live GPU numerical validation.
