# bf16-warp-gemv-decode
kind: iteration   agent: codex   ts: 2026-07-28T11:02:42Z
git_sha: 9bc3a33
files: [crates/smid-codegen-cuda/src/kernels.rs:238,crates/smid-runtime/src/engine.rs:1570,crates/smid-component-tests/src/l1.rs:1390]

## Change
Added a runtime-JIT BF16-weight warp-GEMV companion for every promoted weighted MatMul. One warp now owns each `(request row, output column)` dot product and its lanes read consecutive values from the Hugging Face `(n, k)` weight row before a shuffle reduction. Runtime dispatch selects this path for weight-only decode batches up to eight rows and always for single-row decode; larger activation-BF16 batches retain the existing WMMA path. Strict L1 now requires the GEMV symbol for every BF16 case, and a CUDA 12.6 compile-only smoke test covers the exact GEMV+WMMA source.

## Why
The current exact-quality L4 campaign deliberately disables activation WMMA after the paid Qwen trace failed quality, leaving the BF16-weight/F32-activation fallback as its live path. That fallback assigned one thread per output, so adjacent warp lanes read different weight rows `k * sizeof(bf16)` bytes apart. For Qwen-sized projections this defeats coalescing across all 197 promoted MatMuls per pass. The new layout makes each warp's weight reads contiguous without changing stored weights, activation precision, graph semantics, or the campaign quality policy.

## Verify
- Focused host checks: 70/70 `smid-codegen-cuda`, 102/102 `smid-runtime`, and 20/20 active `smid-component-tests` passed; one diagnostic component test remains intentionally ignored.
- The new emission tests prove the GEMV symbol, F32/BF16/F32 ABI, HF `w[col*k+i]` layout, lane-strided K traversal, warp shuffle reduction, and dual GEMV/WMMA symbol emission for aligned shapes.
- Runtime policy tests prove M=1 always uses GEMV, weight-only M<=8 uses GEMV, M>8 stays on the tiled fallback, and activation-WMMA M>1 remains on WMMA.
- The exact generated source compiled to cubin under the existing `nvidia/cuda:12.6.0-devel-ubuntu22.04` image for `sm_80`; no GPU or driver was required.
- Full gate passed: `cargo test --workspace --no-fail-fast --quiet`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`, and `git diff --check`.
- No paid instance was provisioned and cloud spend was $0. No throughput speedup is claimed without silicon measurement.
- Reclaimed 10.9 GiB of disposable dev/test output after validation. The current Qwen schema-v10 build, source checkpoint, release cache, and portable binary remain local.

## Next
Commit and push this kernel checkpoint, then build and publish a portable binary from the pushed revision and repin the L4 campaign to it. The existing schema-v10 Qwen model remains runtime-JIT compatible, so do not duplicate its 15.24 GB immutable object. Run only read-only preflight unless a fresh paid L4 approval is given.
