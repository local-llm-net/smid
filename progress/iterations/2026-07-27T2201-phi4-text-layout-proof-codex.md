# phi4-text-layout-proof
kind: iteration   agent: codex   ts: 2026-07-27T22:01:37Z
git_sha: 65ea662
files: [crates/smid-ingest/src/ir_builder.rs, docs/03-ingestion.md]

## Change

Prove canonical Microsoft Phi-4 text checkpoints use the existing verified
Phi fused lowering rather than introducing an unsafe alias. The regression
uses the official `model_type: phi3`, standard RoPE theta 250,000, untied LM
head, GQA dimensions, fused QKV, and fused gate/up layout. Documentation now
lists Phi-4 text alongside Phi-3/3.5.

Primary evidence:

- https://huggingface.co/microsoft/phi-4/blob/main/config.json
- https://huggingface.co/microsoft/phi-4/blob/main/model.safetensors.index.json

`model_type: phi4mm` remains rejected: it has multimodal adapters and partial
rotary semantics outside the text Phi lowering.

## Verify

- The synthetic shape-equivalent Phi-4 checkpoint passes full operand/shape
  validation, builds valid SSA, and references `qkv_proj`, `gate_up_proj`, and
  the untied `lm_head.weight`.
- Full workspace tests passed, including 29/29 ingest and 101/101 runtime
  tests; the existing component diagnostic remains the only ignored test.
- Workspace clippy with `-D warnings`, formatting, and diff checks passed.

## Next

Commit and push the proof, then refresh the L1 artifact so the pinned release
contains both Gemma 3 schema-v10 and explicit Phi-4 layout coverage.
