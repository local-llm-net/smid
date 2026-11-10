# Strategy

## Product thesis (retired)

Smid began as a deployment compiler for teams serving a stable dedicated
Qwen2.5-7B fine-tune on NVIDIA L4, with a falsifiable gate of ≥1.7× pinned
tuned vLLM throughput at exact quality. The best retained measurement is
about 0.356×. A 2026 commercial and literature survey concluded that this
niche does not support a standalone commercial product against free runtimes
and platform compilers. See
[commercial-relevance-survey](research/commercial-relevance-survey.md).

## Current framing

Smid is an **experimental open-source research prototype** under Apache-2.0.
The goal is to keep a clean, honest codebase that others can read, reproduce,
and fork — not to sell inference capacity or compete with vLLM/SGLang as a
serving product.

Useful research surfaces that remain:

- immutable, content-addressed `.smid` bundles with capability manifests
- exact-output discipline and paired same-host evaluation
- attribution-before-optimization methodology
- typed IR → selection → CUDA codegen pipeline for a narrow model/GPU pair

## Explicit non-goals (unchanged unless revived with evidence)

- commercial throughput claims without retained paired evidence
- general cross-hardware compilation as a product promise
- a training or fine-tuning service
- a generic quantization/compression toolkit
- arbitrary Hugging Face architectures
- multi-tenant or multi-node serving
- approximate algorithms without a declared quality budget

## What success looks like now

1. The repository builds, documents its limits, and retains negative results.
2. Contributors can reproduce local checks without paid GPUs.
3. Optional paid runs remain ceiling-gated and evidence-backed.
4. Any future performance work starts from time attribution, not kernel hunches.
5. If components prove reusable, they can be extracted; Smid itself stays a
   research tree, not a stealth product relaunch.
