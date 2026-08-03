# Confidence batched fixtures

## Paid batch

- H100 run `2d09872e-8660-4d74-b2be-076984cff78d` on instance `46741007` died before onstart and was reaped after the 30-second dead-host grace. Spend: `$0.0681`. Provider offer `41819336` should be excluded from future runs.
- L4 run `742e712e-47f8-470c-aea9-55f84a4c899b` on instance `46741108` completed the full confidence workload and uploaded `confidence.json`. Spend: `$0.0359`.
- Total batch spend was `$0.1040`; teardown verification found zero Smid-labelled instances.

## Proven results

- L1 physical CUDA kernels: `44/44` passed on SM 8.9.
- L2 semantic fingerprints: `17/17` passed, including corrected softmax and fused MatMul→SiLU boundaries.
- Static six-family decode matrix, exact-prefill tiling, and packed BF16 GEMV produced no experiment failures.
- Packed BF16 GEMV geometric-mean speedup was `1.0889x`; exact-prefill K32 was `0.9779x` in this run, so policy gating must remain per-SKU and evidence-driven.

## Root causes for 19 retained cells

- Eighteen batched-decode cells were harness/runtime-contract failures. Fifteen expected the single-request nested fusion counters even though the physical split batch path correctly emitted only one `kv_append` plus one `batched_attention` launch per step. Three Qwen2 cells reached BiasAdd with an empty host-weight map.
- The greedy-prefill cell reached Gather with the same empty direct-CUDA host-weight map and reported missing `model.embed_tokens.weight`.
- `compile_cuda_with_weights` uploaded device weights but initialized `Engine::weights` empty. `from_binary` later repaired its own engine, masking the public-constructor bug from direct confidence engines.

## Code changes

- Direct CUDA compilation now retains exactly the host weights required for CPU boundaries and fallbacks. This restores embedding, projection biases, norm weights, and unpromoted matmuls without duplicating device-only matrices.
- Batched split launch validation now matches the production runtime: per-node projections plus one request-grid attention/KV append. The one-launch arm still requires every full-decode fusion counter to advance exactly once per step.
- Added regression tests for the observed 640-launch split telemetry and for retained host-weight names/values.

## Next experiment

Rebuild and rerun the confidence batch with offer `41819336` added to H100 quarantine. The expected learning is full population of all 18 batched cells plus greedy-prefill telemetry; numerical and speedup gates then decide which family/batch/SKU tiers enter runtime policy.
