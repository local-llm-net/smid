# gemma3-text-dual-rope
kind: iteration   agent: codex   ts: 2026-07-27T21:54:13Z
git_sha: 0b185ed
files: [crates/smid-ingest/src/ir_builder.rs, crates/smid-ir/src/ops.rs, crates/smid-runtime/src/engine.rs, crates/smid-codegen-cpu/src/kernels.rs, crates/smid-codegen-cuda/src/kernels.rs]

## Change

Add an exact text-only Gemma 3 lowering for `model_type: gemma3_text`:

- mandatory head-sized Q/K RMSNorm before RoPE;
- checkpoint-defined local/full layer policy (canonical interval six);
- local sliding-window versus global full attention;
- separate local/global RoPE theta bases;
- current nested `rope_parameters` and legacy `rope_local_base_freq` fields;
- uniform linear full-attention RoPE in shared CPU/CUDA execution;
- BF16-rounded embedding scale;
- inherited Gemma four-norm residual blocks and GELU-tanh MLP.

Schema v10 adds `RopeScaling::Linear`. Top-level multimodal `model_type:
gemma3` remains explicitly unsupported rather than silently discarding the
vision tower.

Primary implementation reference:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma3/modular_gemma3.py

## Verify

- Gemma 3 graph coverage proves five local layers followed by one full layer,
  12 Q/K norm nodes, BF16-rounded embedding scaling, local theta 10,000, full
  theta 1,000,000, and factor-8 linear full-attention RoPE.
- Legacy and current RoPE configuration formats are covered.
- Multimodal, bidirectional, and noncanonical layer policies fail closed.
- Linear RoPE has schema round-trip, CPU numeric, emitted CPU, and emitted
  CUDA regression coverage.
- Full workspace tests passed, including 28/28 ingest and 101/101 runtime
  tests; the existing component diagnostic remains the only ignored test.
- Workspace clippy with `-D warnings`, formatting, and diff checks passed.

## Next

Commit and push schema-v10 Gemma 3 text support, then build/upload/pin a fresh
L1 release and perform read-only cloud preflight. Real checkpoint and strict
CUDA validation remain separate cloud-gated evidence.
