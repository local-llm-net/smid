# packed-gemv-fused-topology-ab
kind: iteration   agent: root   ts: 2026-08-01T11:25:03Z
files: [crates/smid-component-tests/src/l1.rs:2060,crates/smid-cli/src/main.rs:1100]

## Change

Expanded the packed BF16 GEMV confidence experiment from two standalone shapes to a four-topology model-family matrix: standalone 4096-wide attention, standalone 11008-wide MLP expansion, fused MatMul→SiLU MLP, and fused shared-input 4096/1024/1024 GQA Q/K/V. Each case still compiles independent scalar and packed engines, alternates arm order, records every raw timing, and checks the final device output within the per-element F32 tolerance.

The confidence reader now requires all four named topologies before it can recommend enablement. Older documents remain deserializable and return `collect-more` rather than silently standing in for fused-path evidence. Promotion continues to use the minimum per-topology paired median and maximum relative MAD, so a standalone win cannot hide a fused regression.

## Verify

- `cargo test --workspace`: pass across all crates and doc tests.
- `cargo clippy --workspace --all-targets -- -D warnings`: pass.
- `cargo check --workspace --all-targets`: pass.
- Confidence policy tests: 8/8 pass, including incomplete/legacy telemetry, every-topology minimum speedup, numerical rejection, and fused topology labels.
- The experiment forces `SMID_FUSED_MATMUL=1`; standalone cases remain single-node while SiLU and QKV cases exercise their fused runtime groups. Direct per-node BF16/GEMV registration is required for every projection before timing begins.
- `cargo fmt --all -- --check` and `git diff --check`: pass.
- Paid GPU spend: $0.00; no Vast instance or volume was provisioned.

## Next

Commit and push the broader batch. The accumulated source now includes production fused packed dispatch plus an A/B that measures it directly. Build the next portable confidence artifact only after selecting whether one more local kernel improvement belongs in this batch; when cut, add `SMID_PACKED_BF16_GEMV=1` to the campaign runtime so full L1/L2 exercises the candidate while the paired experiment preserves scalar attribution internally.
