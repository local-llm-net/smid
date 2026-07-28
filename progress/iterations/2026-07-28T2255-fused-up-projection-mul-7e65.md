# fused-up-projection-mul
kind: iteration   agent: codex   ts: 2026-07-28T22:55:05Z
files: [crates/smid-codegen-cuda/src/fusion.rs:209,crates/smid-codegen-cuda/src/fused_kernels.rs:211,crates/smid-runtime/src/engine.rs:1835,crates/smid-component-tests/src/l1.rs:690,docs/development/progress-analysis.md:157]

## Change

Made the second real gated-MLP boundary executable as one kernel. Weighted MatMul→Mul fusion now accepts the activated gate as a second external device input; specialized BF16 WMMA, decode-GEMV, and tiled-prefill variants multiply it at the sole logical output store. Runtime resolves both operands by graph topology and launches the matching two-input ABI. Arbitrary binary Add remains excluded.

## Verify

- Fusion and emitter regressions prove Add stays separate, Mul fuses, the ABI orders input_0/input_1/output_0, and all exact stores index the logical row/column.
- Llama, Mistral, Qwen, and Gemma ingest tests prove adjacent gate→activation and up→Mul pairs; the real two-layer Llama pipeline exposes both fusion groups per layer.
- Exact generated source containing both MLP groups compiled for sm_80 with CUDA 12.6 NVCC.
- Paid L1 grew 28→30 with exact M=1/M=16 MatMul→Mul cases; the expanded local reference suite passed 27/27.
- Full workspace tests passed; smid-codegen-cuda 73/73 and smid-runtime 106/106. Warning-as-error workspace clippy, formatting, and diff hygiene passed.
- At Qwen2.5-7B dimensions, the two MLP epilogues remove 56 launches and 8,486,912 bytes (8.09 MiB) of intermediate traffic per generated token when validated and enabled.

## Next

Commit and push this implementation checkpoint, publish its portable binary, pin the campaign to the immutable artifact, and run the read-only Vast/storage preflight. Keep paid compute and production fusion flags off pending strict live validation.
