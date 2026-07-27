# single-launch-batched-kv-append
kind: iteration   agent: codex   ts: 2026-07-27T08:30:00Z
git_sha: c0757ae
files: [crates/smid-codegen-cuda/src/kernels.rs, crates/smid-codegen-cuda/src/emitter.rs, crates/smid-runtime/src/engine.rs, crates/smid-component-tests/src/l1.rs, crates/smid-cli/src/main.rs, campaigns/l1-real.yaml]

## Change

Replace batched decode's two per-request K/V cache-copy launches with one
`smid_batched_kvwrite` launch per attention layer. The new kernel consumes the
same four-word-per-request metadata buffer as batched attention, writes both K
and V rows to request-local cache pointers, and leaves the metadata resident
for the following batched attention launch.

Add a direct batched-module runtime entry point and a three-request,
multi-step GQA component case. Strict CUDA verification now requires successful
launch counters for both the packed K/V writer and batched attention.

## Why

The previous path reduced attention itself to one launch but still issued
`2 × batch_size` small strided-copy kernels per layer and decode step. At batch
8 across a 28-layer model, that is 448 cache-copy launches per generated token.
The packed writer reduces this to 28 without merging request histories or
introducing host round-trips.

The paid L1 suite previously exercised only `KvBatchRef::Single`, so a
batched-only CUDA regression could pass unnoticed. The new case validates
distinct Q/K/V rows, independent cache histories, GQA head mapping, and repeated
decode steps through the real batch dispatch.

## Verify

- `cargo test --workspace --no-fail-fast --quiet`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Focused batched-attention and full L1 CPU reference suites pass.
- Paid L1 suite grows from 19 to 20 cases.
- No paid GPU instance was provisioned.

## Next

Build and upload a content-addressed release artifact, pin it in `l1-real`, and
run the read-only cloud preflight. Then use a fresh explicitly approved GPU run
to validate the strict multi-request CUDA path before performance benchmarking.
