# qwen3-dense-qk-norm
kind: iteration   agent: codex   ts: 2026-07-27T19:38:08Z
git_sha: a94b050
files: [crates/smid-ingest/src/ir_builder.rs, crates/smid-cli/tests/e2e.rs, docs/03-ingestion.md, docs/roadmap/phase-2-approximation.md]

## Change

Add an exact dense-Qwen3 ingestion path. `model_type: qwen3` now uses the
verified dense Qwen graph and inserts mandatory per-head Q/K RMSNorm nodes
between each projection and RoPE, referencing the checkpoint's head-sized
`q_norm.weight` and `k_norm.weight` tensors.

The implementation follows the official Qwen3-8B configuration and
Transformers lowering:

- https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json
- https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py

Unsupported Qwen3 sliding-attention, projection-bias, custom
`rope_parameters`, activation, and MoE variants fail closed instead of being
silently treated as Qwen2/Llama. No IR schema bump is needed: Q/K RMSNorm uses
the existing serialized `Norm` op and its shared CPU/CUDA execution.

## Verify

- Ingest suite: 25/25 passed.
- Graph tests prove `q_proj/k_proj -> head-sized RMSNorm -> RoPE` ordering.
- Weight validation tests require both Q/K norm operands and enforce exactly
  `head_dim` elements.
- Rejection tests cover sliding layers, attention bias, custom RoPE
  parameters, non-SiLU activation, and `qwen3_moe`.
- Full workspace tests passed, including 100/100 runtime tests; the existing
  component diagnostic remains the only ignored test.
- Workspace clippy with `-D warnings`, formatting, and diff checks passed.

## Next

Build and pin a reproducible local L1 artifact for the Qwen3-capable release,
then audit the next dense major-family gap. Real Qwen3 checkpoint/silicon
validation remains cloud-gated.
