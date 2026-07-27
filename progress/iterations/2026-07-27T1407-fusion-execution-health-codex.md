# fusion-execution-health
kind: iteration   agent: codex   ts: 2026-07-27T14:07:24Z
git_sha: 21fb809
files: [crates/smid-runtime/src/engine.rs, crates/smid-runtime/src/server.rs, crates/smid-component-tests/src/l1.rs]

## Change

Expose the compiled fusion topology and successful CUDA launch counters in the
runtime health contract. `fusion_plan` now reports all multi-node groups plus
the exact weighted MatMul+Elementwise and MatMul+Bias group counts;
`cuda_launches` reports tensor-core, generic fused, fused MatMul+Bias, packed
batched K/V write, and batched-attention launches.

Track MatMul+Bias launches only after the fused kernel returns successfully.
Strengthen the strict learned-bias L1 case to require that pattern-specific
counter, so an unrelated fused launch can no longer satisfy its executable
contract.

## Why

First-fire logs and generic fusion counters cannot tell a long-running
Qwen-family serve or benchmark lane whether the compiled module contains the
projection-bias topology or whether that exact path remains live. Stable
static and dynamic health fields make the intended launch reduction
continuously machine-verifiable without parsing logs.

## Verify

- The weighted MatMul+Bias topology regression reports one multi-node group,
  one MatMul+Bias group, and zero MatMul+Elementwise groups.
- Stub health explicitly returns null for both engine-owned telemetry objects.
- Focused runtime tests passed all 95 tests.
- Focused component tests passed 19 tests with the existing hardware test
  ignored.
- Full workspace tests passed with no failures and the same one existing
  ignored hardware test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.
- No paid instance was provisioned.

## Next

Build and upload a release containing this health contract, pin the strict L1
campaign to its content-addressed artifact, and repeat local validation plus
read-only Vast preflight. A future paid Qwen lane should require both a
non-zero `fusion_plan.matmul_bias_groups` and increasing
`cuda_launches.fused_matmul_bias`.
