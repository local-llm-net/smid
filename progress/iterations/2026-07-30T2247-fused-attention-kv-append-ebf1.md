# fused-attention-kv-append
kind: iteration   agent: dipankar   ts: 2026-07-30T22:47:04Z
git_sha: a02cb42
files: [crates/smid-codegen-cuda/src/kernels.rs,crates/smid-runtime/src/engine.rs,crates/smid-component-tests/src/l1.rs]

## Change

- Moved K/V-cache persistence into the single-request flash-attention kernel.
- Extended batched decode and ragged-prefill attention kernels to read current K/V rows directly and persist them through request-local cache pointers in the same launch.
- Deleted the three legacy standalone K/V writer kernels, their runtime symbol registration, and their launch paths.
- Added strict telemetry for attention-owned K/V persistence and zero legacy writer launches.

## Why

- A single-request attention step previously launched two cache-copy kernels before attention. The fused path removes two launches per layer: 56 per generated token across Qwen2.5-7B's 28 layers.
- Batched decode and ragged prefill previously launched one packed writer before attention. They now remove one launch per layer.
- Current rows are read directly from K_now/V_now during scoring. Exactly one Q-head block per KV head writes the cache for future invocations, so no grid-wide barrier or duplicate cache dependency is required.

## Verify

- CUDA 12.6 compiled the exact 38 KiB generated source for sm_90 into a 204 KiB PTX.
- Source tests cover single-request, batched decode, and ragged-prefill append/scoring branches; codegen passes 79/79.
- Runtime passes 108/108 and component tests pass 20/20 with one diagnostic ignored.
- The complete workspace suite passes, including CLI 46/46 and real-model e2e topology.
- `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`, and `git diff --check` pass.

## Next

- Preserve this faster code cadence and prototype paired-column decode Q/K projection plus RoPE while retaining the existing tiled-prefill QKV path as a fallback.
