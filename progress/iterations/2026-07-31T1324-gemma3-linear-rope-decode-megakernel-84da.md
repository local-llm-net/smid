# gemma3-linear-rope-decode-megakernel
kind: iteration   agent: root   ts: 2026-07-31T13:24:18Z
git_sha: 26d2d9c
files: [crates/smid-codegen-cuda/src/fusion.rs,crates/smid-codegen-cuda/src/kernels.rs,crates/smid-runtime/src/engine.rs,crates/smid-component-tests/src/l1.rs]

## Change

Extended the decode QKV→per-head Q/K RMSNorm→RoPE→attention boundary from unscaled RoPE to a shared uniform linear frequency divisor. Gemma 3 local/global attention layers with matching Q/K factor-8 schedules now use the same one-launch megakernel as the Qwen 3 topology. The exact split fallback retains fused QKV and fused linear-RoPE attention around the two norm launches. Mismatched factors and all per-pair scaling schemes continue to fail closed.

Added a 41st paid L1 numerical case at Gemma 3 1B-like production geometry: 4 Q heads, 1 KV head, head dimension 256, hidden size 1152, factor 8, and four decode steps. The reference path applies the uniform frequency divisor independently.

## Verify

- Focused fusion, emitter, kernel-source, runtime, and component tests passed.
- Local attention-tag numerical suite passed 8/8.
- Full `cargo test --workspace --all-targets` passed.
- Strict `cargo clippy --workspace --all-targets --all-features -- -D warnings` passed.
- `cargo fmt --all -- --check` and `git diff --check` passed.
- CUDA 12.6 compiled the generated production geometry for both targets.
- sm_89 megakernel: 40 registers, 45,264 bytes shared memory, 32-byte stack, zero spills.
- sm_90 megakernel: 32 registers, 45,264 bytes shared memory, 32-byte stack, zero spills.
- Split linear-RoPE attention fallback: 38/34 registers on sm_89/sm_90, 33,856 bytes shared memory, zero spills.
- Paid GPU spend: $0.00.

## Next

Commit and push this source batch, then audit and implement the next high-impact family boundary: static per-pair Llama 3 RoPE factors in the fused decode attention and Q/K-normalized megakernel paths. Package a new confidence artifact only after several source improvements have accumulated.
