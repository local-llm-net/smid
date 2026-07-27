# fused-elementwise-execution-health
kind: iteration   agent: codex   ts: 2026-07-27T14:34:14Z
git_sha: 9961024
files: [crates/smid-runtime/src/engine.rs, crates/smid-runtime/src/server.rs, crates/smid-component-tests/src/l1.rs, crates/smid-cli/src/main.rs, docs/development/vastai-workflow.md]

## Change

Give weighted MatMul+unary-Elementwise fusion the same pattern-specific proof
already available for learned MatMul+Bias. The engine now counts successful
MatMul+Elementwise launches separately, `/health` exposes
`cuda_launches.fused_matmul_elementwise`, and strict L1 requires both f32 and
BF16 fused-SiLU cases to increment that exact counter.

Generalize benchmark fusion acceptance into a table-driven contract. Campaigns
can independently require:

- `SMID_REQUIRE_FUSED_MATMUL_ELEMENTWISE=1` for gated-MLP families such as
  Llama, Mistral, and Gemma;
- `SMID_REQUIRE_FUSED_MATMUL_BIAS=1` for families such as Qwen with learned
  projection biases.

When both are enabled, startup validates both static topologies and one
post-measurement health fetch must show growth in both successful-launch
counters before any baseline starts.

## Verify

- A pure topology regression identifies one weighted MatMul+Elementwise group
  and no MatMul+Bias group.
- Benchmark tests arm both contracts, accept independent counter growth, and
  reject a stalled Elementwise counter with exact before/after values.
- Runtime tests passed all 96 tests.
- CLI tests passed all 43 unit tests and both integration tests.
- Component tests passed 19 tests with the existing diagnostic test ignored.
- Full workspace tests passed with no failures and the same one ignored test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.
- No paid instance was provisioned.

## Next

Publish and pin the refreshed release, repeat the local six-tag fallback slice
and read-only L1 preflight, then require fresh explicit approval for strict
CUDA proof. Only after that proof should the matching family-specific
benchmark requirements and fusion flags be enabled in a paid campaign.
