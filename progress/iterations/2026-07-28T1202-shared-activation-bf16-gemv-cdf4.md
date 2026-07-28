# shared-activation-bf16-gemv
kind: iteration   agent: codex   ts: 2026-07-28T12:02:54Z
git_sha: da00186
files: [crates/smid-codegen-cuda/src/kernels.rs:93,crates/smid-runtime/src/engine.rs:484]

## Change
Reworked the BF16-weight decode GEMV from one warp/block/output into eight output warps per 256-thread block. Each block cooperatively stages a 256-value F32 activation tile once in shared memory; its eight warps reuse that tile while reading eight contiguous Hugging Face BF16 weight rows. Runtime launch dimensions now derive from public codegen constants, and pure policy tests pin the exact grid/block contract.

## Why
The first coalesced GEMV fixed strided weight transactions but still scheduled one CUDA block and reread the complete activation vector for every output. For the retained real Qwen2.5-7B config (28 layers, hidden 3584, intermediate 18944, vocab 152064), that shape schedules 1,542,656 GEMV blocks per generated token across promoted projections. Eight output warps reduce this to 193,004 blocks and reduce repeated activation reads by 8x. Per-lane K traversal and warp-shuffle reduction remain in the same order, so tiling does not introduce another numerical policy.

## Verify
- Emission tests prove eight warps, 256 threads, the shared 256-F32 activation tile, coalesced HF `w[col*k+weight_k]` reads, two block barriers per K tile, full-warp reduction, and partial-N masking.
- Runtime tests prove Qwen hidden-size launch `(448,1,1)x(256,1,1)`, eight-row partial-N launch `(2,8,1)x(256,1,1)`, and Qwen vocabulary launch `(18992,1,1)x(256,1,1)`.
- The exact generated GEMV+WMMA source compiled to cubin under `nvidia/cuda:12.6.0-devel-ubuntu22.04` for sm_80 without a GPU.
- Full gate passed: `cargo test --workspace --no-fail-fast --quiet`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`, and `git diff --check`; runtime was 103/103.
- No paid compute was used and no measured throughput claim is made. Reclaimed 9.6 GiB of disposable dev/test output after validation; retained the release cache, current schema-v10 Qwen build, source checkpoint, and portable artifact.

## Next
Commit and push this checkpoint, then build/publish a portable binary from the pushed revision, reuse the compatible schema-v10 Qwen model object, repin the L4 campaign, and perform only dry-run/read-only preflight without fresh paid approval.
