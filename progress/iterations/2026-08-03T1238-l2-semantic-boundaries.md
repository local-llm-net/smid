# l2-semantic-boundaries
kind: iteration   agent: codex   ts: 2026-08-03T12:38:13Z
git_sha: 695ead608d97df734ef9a3bf27651f06ef2a5973
files: [crates/smid-component-tests/src/l2.rs,crates/smid-runtime/src/engine.rs,crates/smid-eval/src/fingerprint.rs]

## Change

- Ran the corrected physical-dispatch confidence batch on H100 SXM and L4.
- Fixed the L2 softmax fixture to encode the normalized row width instead of the axis-like sentinel `0`.
- Fused execution now reports every materialized external output under its semantic producer node rather than attributing a tail epilogue value to the fusion head.
- L2 comparison projects the unfused reference only across proven folded intermediates while requiring every external fusion boundary to be observed.
- Fingerprint comparison now rejects node-ID or op-kind drift even when two output hashes happen to match.

## Why

- H100 run `aa19b94a-07a6-4aac-87a6-1fb9955419dc` and L4 run `b451d179-5750-4437-ae3a-dcfa3692d3f2` both cleared all 44 L1 cases, then produced the identical L2 result: 14/17 passed.
- Both softmax real fingerprints were all zero because CUDA received width zero; the CPU fallback had silently interpreted the invalid width as whole-tensor softmax.
- The fused MatMul→SiLU output matched the reference SiLU tail after FP16 canonicalization, but was recorded as node 0 and compared against the eliminated pre-SiLU MatMul output.
- Every failing and reference fingerprint was byte-identical across the two GPU architectures, ruling out SKU-specific numerical behavior.
- Total paid spend was $0.3790: $0.3322 on H100 and $0.0468 on L4. Both owned instances were terminated.

## Verify

- `cargo test -p smid-eval fingerprint::tests`
- `cargo test -p smid-component-tests l2::tests`
- `cargo test --workspace --no-fail-fast`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- All checks pass.

## Next

- Push the semantic-boundary fixes, rebuild the portable Bullseye binary, and repin the confidence campaign.
- Re-run H100 and L4 together. A clean L2 advances both architectures into the full major-family megakernel timing matrix; any shared failure becomes the next implementation batch.
