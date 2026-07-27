# fused-bias-l1-contract
kind: iteration   agent: codex   ts: 2026-07-27T13:58:52Z
git_sha: 5e44128
files: [crates/smid-component-tests/src/l1.rs, crates/smid-cli/src/main.rs]

## Change

Promote BF16-WMMA MatMul+Bias fusion from codegen-only coverage into the paid
L1 executable contract. Add a deterministic Qwen-style two-node case whose
capture packs both named checkpoint resources: a 320x320 projection weight and
a 320-element learned bias.

The verifier splits and loads both resources before CUDA compilation, compares
against `bf16(a) @ bf16(W)^T + bias`, and classifies the case as both
tensor-core and fused. In strict mode it now fails unless the BF16 device
weight and WMMA companion exist, the WMMA launch counter increments, fusion is
enabled, and the fused launch counter increments.

## Verify

- The expanded L1 inventory contains 23 cases and three tensor-core cases.
- The strict six-tag release slice now selects 14 cases, including the new
  multi-resource fused-bias contract.
- The full CPU verifier suite passes all 21 representative cases, including
  the packed MatMul+Bias resource/reference path.
- Full workspace tests passed, including all 95 runtime tests and the
  pre-existing single ignored component test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.
- No paid instance was provisioned.

## Next

Build, upload, and pin the refreshed release, repeat the 14-case local slice,
and run read-only L1 preflight. With fresh explicit approval, the next strict
CUDA run will directly prove both WMMA and fused MatMul+Bias execution.
