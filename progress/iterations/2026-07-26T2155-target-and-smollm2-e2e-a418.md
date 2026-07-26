# target-and-smollm2-e2e
kind: iteration   agent: codex   ts: 2026-07-26T21:55:24Z
files: [crates/smid-codegen-cuda/src/target.rs, crates/smid-cli/src/main.rs]

## Change

CUDA target parsing now accepts architecture aliases (`sm_90`, `sm_80`,
`sm_89`) and resolves them to representative H100, A100, and L40S SKUs.
Algorithm selection receives the canonical SKU so shorthand inputs do not miss
SKU-specific cuBLASLt candidates.

Unknown targets now fail closed with the supported target list instead of
silently compiling under A100 bandwidth/architecture assumptions.

## Why

A local SmolLM2 preflight using the CLI-documented architecture form `sm_90`
reported that it was silently defaulting to A100. That can produce a valid
artifact tuned for the wrong device while preserving the caller's misleading
target label.

## Verify

- Target unit tests cover canonical H100/H200/A100 plus all SM aliases and
  unknown rejection.
- Recompiled cached SmolLM2-135M-Instruct with `--target sm_90`: no fallback
  warning; complete 271,651,947-byte `.smid`, 272 weights, tokenizer and chat
  template embedded. Local `nvcc` is absent, so source-only CUDA packaging was
  expected.
- Strict-assets local serve reported `engine_ready=true`, CPU fallback,
  484 kernels, tokenizer/template ready, and the canonical model ID.
- A real chat request using `max_completion_tokens=1` completed through the
  35-token prefill and emitted token 57 (`"I"`) with `finish_reason=length`.
- Server was stopped and only the 260 MB temporary artifact directory was
  removed. No cached checkpoint, persistent volume, object, or paid resource
  was modified.

## Next

Run the full workspace gate and push. Broaden model-family fixtures and keep
the next real H100 release measurement behind fresh explicit approval.
