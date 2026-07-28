# exact-bf16-fused-epilogues
kind: iteration   agent: codex   ts: 2026-07-28T14:48:43Z
files: [crates/smid-codegen-cuda/src/fused_kernels.rs:197,crates/smid-runtime/src/engine.rs:1802,crates/smid-component-tests/src/l1.rs:681,crates/smid-cli/src/main.rs:2102,docs/development/progress-analysis.md:157]

## Change
Made BF16 MatMul-to-SiLU and MatMul-to-Bias fusion executable in the production exact-quality weight-only lane. Aligned groups now retain the unsuffixed WMMA symbol and additionally emit an eight-warp shared-activation _gemv companion for M<=8 plus a four-output 32x32 _exact tiled companion for larger M. Runtime registers all three PTX symbols and selects by runtime M, alignment, and the activation-WMMA flag, so exact fusion no longer silently falls back to two launches.

## Verify
- Fused codegen tests: 10/10 passed and assert all three symbols plus exact SiLU/Bias stores.
- Runtime dispatch policy test covers M=1, 8, 9, aligned WMMA, and unaligned exact paths; smid-runtime passed 105/105 in the full gate.
- The paid L1 matrix now contains 28 cases, adding exact fused SiLU and Bias at M=1 and M=16; expanded local verifier passed 25/25.
- Exact emitted standalone and fused BF16 module compiled for sm_80 with NVCC under CUDA 12.6.
- Full workspace tests passed; cargo clippy --workspace --all-targets -- -D warnings, cargo fmt --check, and git diff --check passed.
- Each applicable fusion removes one epilogue launch and the complete intermediate global-memory write/read while retaining F32 activations and increasing-K F32 accumulation.
- Reclaimed 14.7 GiB and 19,223 development-cache files after validation.

## Next
Commit and push this implementation checkpoint. Build and publish the exact portable binary, but keep the production fusion flags off until strict live L1 numerical validation is explicitly approved and passes.
