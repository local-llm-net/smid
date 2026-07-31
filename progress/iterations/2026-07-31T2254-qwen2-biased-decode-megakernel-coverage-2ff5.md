# qwen2-biased-decode-megakernel-coverage
kind: iteration   agent: root   ts: 2026-07-31T22:54:29Z
files: [crates/smid-component-tests/src/l1.rs,crates/smid-cli/src/main.rs,docs/development/gpu-learning-batches.md]

## Change

- Added a full Qwen 2/2.5 decode L1 boundary containing three BF16 Q/K/V projections, three learned BiasAdd nodes, standard Q/K RoPE, attention-owned K/V persistence, and attention in one recognized megakernel group.
- Packed and uploaded distinct `BQ`, `BK`, and `BV` resources through the strict CUDA verifier, extended the independent reference to apply each bias before RoPE/attention, and required the fused bias launch counter in strict mode.
- Expanded paid L1 from 43 to 44 cases and local attention/full matrices from 11/40 to 12/41.

## Why

The fusion planner and emitter nominally supported biased Qwen topology, but no end-to-end strict case proved resource slicing, node ordering, dispatch, cache persistence, or numerical bias application together. This closes a major-family megakernel coverage gap before the next paid confidence artifact.

## Verify

- A biased-versus-zeroed-bias control requires maximum output delta above `1e-3`, so the case cannot pass with ignored bias resources.
- CUDA 12.6 compiled the exact 28Q/4KV/128-head Qwen topology for sm89 and sm90 with zero spill loads/stores. The fused kernel uses 48/32 registers, 28,856 bytes shared memory, and a 32-byte stack frame.
- `cargo test --workspace --all-targets` passed, including the 44-case paid-suite contract and expanded component matrices.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`, formatting, and diff checks passed.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Commit and push this major-family coverage checkpoint, then rebuild and publish one portable artifact containing the complete three-change batch: cache-tiled softmax, architecture-tiered projection microtiles, and biased Qwen decode coverage. Repin and read-only preflight the paired H100/L4 campaign without provisioning.
