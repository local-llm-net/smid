# fused-bias-benchmark-acceptance
kind: iteration   agent: codex   ts: 2026-07-27T14:18:37Z
git_sha: 6120719
files: [crates/smid-cli/src/main.rs, docs/development/vastai-workflow.md, campaigns/l4-bench.yaml]

## Change

Add an opt-in, fail-closed served-model acceptance contract for learned
MatMul+Bias fusion. When a benchmark campaign sets
`SMID_REQUIRE_FUSED_MATMUL_BIAS=1`, `smid bench` now:

1. validates the environment flag before opening a large model or spawning a
   server;
2. requires release-ready CUDA health plus at least one compiled weighted
   MatMul+Bias fusion group before measurement;
3. records the pattern-specific successful-launch counter;
4. measures Smid alone;
5. requires that exact counter to increase before killing Smid or launching
   any baseline.

Missing, malformed, zero-topology, unavailable, and stalled-counter health all
abort before baseline setup can consume additional paid time. The requirement
is opt-in so model families without learned projection bias remain valid.

Document the contract and correct the dormant L4 campaign commentary: BF16
fusion is implemented, but its activation and acceptance flags remain off
until the refreshed binary/model pair passes strict L1 CUDA validation.

## Verify

- New unit coverage accepts positive topology with counter growth.
- It rejects zero/missing topology, missing counters, and unchanged counters
  with actionable before/after values.
- Focused CLI validation passed 43 unit tests and both integration tests.
- Full workspace tests passed with no failures and the existing one ignored
  hardware test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.
- No paid instance was provisioned.

## Next

Publish and pin the refreshed release, then repeat local fallback validation
and read-only L1 preflight. With fresh explicit approval, strict CUDA L1 must
prove the learned-bias path before enabling both
`SMID_FUSED_MATMUL=1` and `SMID_REQUIRE_FUSED_MATMUL_BIAS=1` in the Qwen L4
campaign.
