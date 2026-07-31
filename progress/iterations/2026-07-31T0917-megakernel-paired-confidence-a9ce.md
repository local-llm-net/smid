# megakernel-paired-confidence
kind: iteration   agent: dipankar   ts: 2026-07-31T09:17:28Z
files: [crates/smid-runtime/src/engine.rs:2053,crates/smid-component-tests/src/l1.rs:1529,crates/smid-cli/src/main.rs:353]

## Hypothesis

The full decode megakernel should be evaluated against the established two-launch fused path, not a six/nine-node fallback. Pairing both paths in one engine and alternating their execution on the same GPU should isolate the value of eliminating the QKV-to-RoPE/attention boundary.

## Implementation

- Emit nested `smid_fused_<head>_qkv_{gemv,exact}` and `smid_fused_<head>_rope_attention` symbols beside every eligible full decode symbol.
- Route full groups through those two fused kernels when `SMID_FUSED_DECODE_MEGAKERNEL` is disabled or the one-launch path is ineligible.
- Register all nested symbols in both CUDA compilation paths and preserve launch counters.
- Add `component-tests confidence`, which batches 38 L1 cases, 17 L2 real-family graphs, and an alternating paired A/B benchmark.
- Emit `smid.confidence-batch.v1` JSON with raw samples, median throughput, numerical error, and launch deltas.
- Add a two-job H100/L4 campaign bounded to the approved $20 session ceiling.

## Validation

- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --workspace`
- Exact generated decode A/B CUDA source compiled with CUDA 12.6 `nvcc -O3` for `sm_90` and `sm_89`.
- Generated source contains the one-launch symbol and both nested fallback families.
- No GPU instances were provisioned during this iteration.

## Next

Build and publish the immutable binary, pin the campaign to its key and git SHA, run a no-spend live market preflight, then execute the approved H100/L4 batch when spend execution is intentionally enabled.
