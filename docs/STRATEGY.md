# Strategy

## Product thesis

Smid is a deployment compiler for teams serving a stable, dedicated
Qwen2.5-7B fine-tune on NVIDIA L4. It turns one pinned checkpoint, workload
envelope, and GPU target into a content-addressed bundle. The bundle can feed
Smid's native OpenAI-compatible server or a vLLM adapter without repeating the
analysis and packaging work.

The first customer is not “anyone running an LLM.” It is a team with a
high-volume 7B endpoint, stable weights, predictable request shapes, and enough
GPU spend for a measured throughput improvement to matter. Dedicated support
and compile time are acceptable; runtime uncertainty is not.

## Positioning after research

[ZML v2](https://zml.ai/posts/zml-v2/) is a composable inference stack whose
stated scope includes hardware platforms, memory, I/O, sharding, and attention.
That breadth is valuable, but it is not Smid's wedge. Smid fixes one model
family, one initial GPU, and one exact workload gate so it can exploit stable
weights and shapes more aggressively.

[vLLM](https://docs.vllm.ai/) is the pinned runtime baseline and one planned
bundle consumer, not an enemy format. Its LLM Compressor already exposes
calibration and multiple compression algorithms through maintained workflows
([algorithm guide](https://docs.vllm.ai/projects/llm-compressor/en/stable/steps/choosing-algo/)).
Smid therefore does not differentiate through generic quantization menus.

Smid differentiates through this combination:

- whole-deployment ahead-of-time specialization for immutable weights;
- an exact-output performance gate before any approximation claim;
- evidence-carrying, content-addressed bundles rather than mutable directories;
- native and vLLM adapters from the same analyzed artifact; and
- a deliberately narrow, reproducible L4 workload with cost telemetry.

## Narrow promise, modular internals

Narrow product scope and modular engineering are compatible. The compiler
front end normalizes model inputs into a typed IR. Analysis and selection emit
portable decisions. Target codegen packages hardware-specific payloads. A
versioned bundle exposes capabilities to runtime adapters. Adding a model,
target, or adapter should extend one boundary, not fork the pipeline.

The launch promise remains Qwen2.5-7B/L4 until the exact gate passes. L40S is
the next target because it tests target parameterization without pretending to
be a universal hardware layer. Broader model families remain experiments.

## Falsifiable goal

The north-star gate is at least 1.7x the pinned, tuned vLLM throughput on the
same L4 host for `throughput-batch-8`, with identical prompts, token limits,
tokenizer, successful-request accounting, and matched exact quality. Three
valid paired samples must meet the stability policy in [EVALUATION](EVALUATION.md).

If attribution shows the remaining 4.8x improvement over today's best Smid row
cannot be reached without changing the quality contract or workload, we will
record that result and narrow or stop the native-runtime bet. We will not
replace the gate with an easier retrospective metric.

## Explicit non-goals for preview

- general cross-hardware compilation;
- a training or fine-tuning service;
- a generic quantization/compression toolkit;
- arbitrary Hugging Face architectures;
- multi-tenant or multi-node serving;
- performance claims based on microbenchmarks alone;
- approximate algorithms without a separate declared quality budget.

## Commercial validation

Engineering and discovery run in parallel. Before private beta, recruit three
design partners that already operate a stable 7B endpoint. Capture their model
revision, request distribution, L4/L40S spend, required API subset, acceptable
compile time, deployment constraints, and switching threshold. A partner does
not count if the workload cannot be replayed or if a runtime change has no
economic value.
