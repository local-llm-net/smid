# llama3-static-rope-decode-megakernel
kind: iteration   agent: root   ts: 2026-07-31T14:01:37Z
git_sha: c2c0f01
files: [crates/smid-codegen-cuda/src/fusion.rs,crates/smid-codegen-cuda/src/kernels.rs,crates/smid-component-tests/src/l1.rs,crates/smid-component-tests/src/l2.rs]

## Change

Extended both fused RoPE-attention and the full decode QKV→RoPE→attention megakernel to execute Llama 3.1/3.3 static per-pair frequency divisors. The kernels embed the already-lowered factor schedule under a kernel-local device symbol, so the launch ABI and host preparation remain unchanged. Fusion now requires an even head dimension, exactly `head_dim / 2` finite positive factors, and identical Q/K schedules; malformed, mismatched, and dynamic LongRoPE schedules fail closed.

Added a 42nd paid L1 case using the canonical Llama 3 factor-8 wavelength schedule at 32 Q heads, 8 KV heads, head dimension 128, hidden size 1024, and four decode steps. Its independent reference applies each pair divisor before cache-history attention. Updated L2 to require the newly fused Llama 3 tail rather than the obsolete explicit fallback.

## Verify

- Focused graph, emitter, generated-source, L1 numerical, L2 topology, and CLI suite-accounting tests passed.
- Local attention-tag numerical matrix passed 9/9.
- Full `cargo test --workspace --all-targets` passed.
- Strict `cargo clippy --workspace --all-targets --all-features -- -D warnings` passed.
- `cargo fmt --all -- --check` and `git diff --check` passed.
- CUDA 12.6 compiled the generated production topology for sm_89 and sm_90.
- Decode megakernel: 40 registers, 23,056 bytes shared memory, 32-byte stack, zero spills on both targets.
- Split fused-RoPE attention fallback: 38 registers on sm_89, 33 on sm_90, 16,960 bytes shared memory, 32-byte stack, zero spills.
- Paid GPU spend: $0.00.

## Next

Commit and push the Llama 3 source batch, then rebuild the portable confidence artifact once for the accumulated Gemma 3 and Llama 3 additions. Repin and preflight the cross-SKU campaign without provisioning; keep dynamic Phi LongRoPE on its exact split path until sequence-length schedule selection can be represented safely inside fusion.
