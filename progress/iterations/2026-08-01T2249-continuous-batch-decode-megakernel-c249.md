# continuous-batch-decode-megakernel
kind: iteration   agent: root   ts: 2026-08-01T22:49:59Z
files: [crates/smid-codegen-cuda/src/kernels.rs:1596,crates/smid-runtime/src/engine.rs:2969]

## Change

Extended the full BF16 QKV→optional bias/QK-norm→RoPE→attention megakernel from single-request decode to true continuous-batch decode. Codegen now emits a companion `<full-kernel>_batched` symbol with request index on `grid.y`; each block resolves its request-local K/V pointers, post-append length, and past length from the established four-word batched-attention metadata ABI. Input/output rows remain packed, weights stay shared across the batch, and no Q/K/V intermediate is materialized.

Runtime registration covers both CUDA compilation paths. `KvBatchRef::Batch` dispatches the one-launch kernel only when the feature flag is enabled, every row has a matching request cache, and each arithmetic or explicit absolute position exactly equals that cache's device history. Contract misses retain the established per-node batched path before cache mutation. The launch grows request-local caches independently, reuses the first cache's per-attention metadata buffer, advances every cache exactly once, and updates fusion/batched-attention/KV telemetry once for the physical launch.

## Verify

- CUDA 12.6 compiled single and batched variants for all six production family sources on sm89 and sm90: 12/12 source/architecture pairs passed with zero spill loads/stores.
- Batched full-kernel register counts on sm89: 48 standard Llama/Mistral, 44 Qwen 2 bias, 48 Llama 3, 65 Qwen 3, 48 Gemma 2, 62 Gemma 3. On sm90: 32 for all except Qwen 2 bias at 40.
- Codegen regression asserts the request metadata ABI, request grid axis, row-packed input/output offsets, and preservation of the single-request kernel.
- Runtime regression covers arithmetic and irregular explicit request ages, including out-of-range rejection.
- `cargo test --workspace --locked`: pass across all unit, integration, and doc tests; smid-runtime now passes 110 tests.
- `cargo clippy --workspace --all-targets -- -D warnings`: pass.
- `cargo fmt --all -- --check` and `git diff --check`: pass.
- Paid GPU spend: $0.00; no Vast instance or volume was provisioned.

## Next

Commit and push the continuous-batch implementation. Add paired batch-size 2/4/8 numerical and timing telemetry to the existing six-family confidence runner before cutting the next portable artifact, so the H100/L4 provision answers both single-request latency and continuous-batch throughput promotion questions together.
