# executable-fusion-topology
kind: iteration   agent: codex   ts: 2026-07-27T14:54:28Z
git_sha: b715d93
files: [crates/smid-codegen-cuda/src/fusion.rs, crates/smid-runtime/src/engine.rs]

## Change

Make executable MatMul-epilogue classification authoritative across the CUDA
fusion pass, runtime dispatch, and `/health` topology summary.

Weighted MatMul may fuse with unary Elementwise epilogues. Binary Add/Mul stays
separate because the runtime's typed fused launch ABI does not pass a second
operand. BiasAdd may fuse only when its learned-bias dimension exactly matches
the MatMul output width. The fusion pass no longer creates groups that runtime
must silently decline, and benchmark topology acceptance can no longer be
armed by those non-executable groups.

## Verify

- MatMul+SiLU and dimension-matched MatMul+Bias still form two-node groups.
- MatMul+binary-Add stays as two singleton groups.
- MatMul+dimension-mismatched BiasAdd stays separate.
- Runtime fusion-plan health reports zero executable MatMul epilogues for the
  adversarial binary case.
- CUDA-codegen tests passed all 65 tests.
- Runtime tests passed all 97 tests.
- Full workspace tests passed with no failures and the existing one ignored
  diagnostic test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.
- No paid instance was provisioned.

## Next

Publish and pin the refreshed release, then repeat local fallback validation
and read-only Vast preflight. Strict CUDA proof remains the gate before
enabling family-specific fusion requirements in paid benchmark campaigns.
