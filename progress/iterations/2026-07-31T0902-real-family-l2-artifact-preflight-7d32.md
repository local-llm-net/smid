# real-family-l2-artifact-preflight
kind: iteration   agent: codex   ts: 2026-07-31T09:02:33Z
files: [crates/smid-component-tests/src/l2.rs:1,crates/smid-runtime/src/engine.rs:4624,crates/smid-cli/src/main.rs:2330,campaigns/l2-real.yaml:1]

## Change
Expanded the paid L2 matrix from 14 to 17 graphs with compact but production-shaped Llama/Mistral standard-RoPE GQA, Llama 3 scaled-RoPE fallback, and Qwen2.5 learned-bias QKV→RoPE→GQA topologies. Added non-zero per-case positions so rotary schedules are observable. L2 capture now threads a real request-local KV cache into the observer; strict paid runs require the CUDA attention launch that also persists K/V, closing the previous compiled-but-unused attention loophole.

Built pushed commit 77b8077 as a portable Bullseye release, published it content-addressed, and repinned both cross-SKU campaigns to that exact binary.

## Verify
Topology tests prove standard RoPE exposes one RoPE+attention fusion group, scaled RoPE exposes none and produces a different FP16-visible rotation, and the interleaved nine-node Qwen learned-bias graph exposes the full decode megakernel opportunity. The public packaged binary passed L1 38/38 and L2 17/17 on CPU fallback. Full workspace tests passed; component tests 21 passed plus 2 diagnostic ignores, runtime 108/108, CLI 49/49 including integrations, CUDA codegen 84/84, strict workspace Clippy, formatting, and diff checks passed. CUDA 12.6 compiled the exact generated Llama/Mistral, Llama 3, and Qwen2 family sources for sm_90.

Portable binary: 32,271,624 bytes; SHA-256 f5253960f3b4e6c28d354f5aef215e7e917309a8a634358c9a6db61e6bd3f8f7; maximum GLIBC requirement 2.30; smid 0.1.0. Published key artifacts/smid-binary/a8/a8c1680b119c0dd1380c90a8772e4eaad8b677c0204af60ab4a9c55d2403fa45 in smid-test.

Final read-only preflights found the exact artifact, zero active/smid-labelled Vast instances, zero volumes, two compatible H100 SXM offers and two L4 offers. Cheapest observed L1 rates were $1.0065/hour H100 and $0.2689/hour L4, projecting $0.21 under the $1.50 session ceiling. L2 observed $2.0027/hour H100 and $0.2719/hour L4, projecting $0.76 under $3.00. No instance or volume was provisioned; compute spend was $0.

## Next
Execute strict cross-SKU L1, then the new 17-case L2 matrix. Preserve per-architecture failures and continue only after both pass. Then add a paired same-host megakernel A/B workload that records throughput and launch telemetry without multiplying model downloads.
