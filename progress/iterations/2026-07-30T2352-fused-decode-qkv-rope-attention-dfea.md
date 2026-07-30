# fused-decode-qkv-rope-attention
kind: iteration   agent: codex   ts: 2026-07-30T23:52:28Z
files: [crates/smid-codegen-cuda/src/kernels.rs,crates/smid-runtime/src/engine.rs,crates/smid-component-tests/src/l1.rs,docs/development/gpu-learning-batches.md]

## Change

- Added an exact single-token megakernel spanning BF16 Q/K/V projection, standard split-half Q/K RoPE, attention, and rotated K/V-cache persistence.
- Assigned one block to each KV head and all Q heads sharing it, so GQA computes K/V projection once while reusing a 256-value input tile across the block.
- Removed Q/K/V output allocations and the boundary between the existing shared-QKV and RoPE-attention launches when `SMID_FUSED_DECODE_MEGAKERNEL=1`.
- Preserved the established tiled/per-node fallbacks for multi-row prefill, scaled RoPE, explicit positions, multi-request batches, unsupported dtypes, missing BF16 resources, and head groups exceeding CUDA's thread limit.
- Added dedicated static/launch telemetry, fail-closed benchmark acceptance, real Llama and biased-Qwen topology coverage, and a production-threshold four-step numerical L1 case.

## Why

- The standard decode attention path still required two launches per layer and materialized all Q/K/V projections between them. The new path reduces that region to one launch: 28 fewer launches per generated token on Qwen2.5-7B and 32 on a 32-layer Llama-family model.
- Keeping all Q heads for one KV head in a block removes the repeated current-K rotation from the previous RoPE-attention fusion and avoids repeating K/V projection under GQA.
- One block per KV head can reduce occupancy despite saving launches and HBM traffic. The path is therefore independently opt-in until paired H100/L4 measurements demonstrate a net end-to-end win.

## Verify

- CUDA 12.6 compiled both generated real-Llama and learned-bias Qwen modules for sm_90.
- Real-model e2e asserts one six-node Llama or nine-node Qwen projection-to-attention group per layer.
- The new 38th paid L1 case keeps every Q/K/V projection above the production BF16 promotion threshold and validates four distinct cache steps against independent BF16 matmul, RoPE, and attention references.
- The complete workspace suite passes: CUDA codegen 84/84, runtime 108/108, CLI 46/46, and component tests 20/20 with one diagnostic ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`, and `git diff --check` pass.

## Next

- Keep the megakernel separately gated, accumulate any remaining high-confidence local changes, then package once and run the planned 38-case H100/L4 L1 batch.
- On the same model inputs, compare `SMID_FUSED_DECODE_MEGAKERNEL=0` versus `=1`; retain per-SKU TTFT, decode throughput, launch counters, and utilization. Promote only where the measured end-to-end result beats the established two-launch path.
