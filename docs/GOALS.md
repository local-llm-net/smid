# Research goals

Smid is an **experimental research testbed**, not a product. It exists so
hypotheses about dedicated LLM deployment compilation can be stated, measured,
and falsified in public.

## What the testbed is for

1. **Ahead-of-time specialization.** Given a pinned checkpoint, workload
   envelope, and GPU SKU, can offline analysis and codegen produce a better
   exact deployment than a strong general runtime on the same host?
2. **Exact-quality discipline.** Keep a path where “faster” never silently
   means “different tokens.” Approximation requires an explicit budget.
3. **Evidence-carrying artifacts.** Content-addressed `.smid` bundles, paired
   same-host benchmarks, and append-only negative results so claims can be
   audited or rejected.
4. **Attribution before invention.** Spend wall-clock time on named regions
   before writing new kernels. Optimistic bounds must beat the remaining gap.
5. **Narrow surface, modular internals.** One model family and one GPU target
   in the working hypothesis so the compiler pipeline stays inspectable. New
   targets or adapters should extend a boundary, not fork the tree.

## Working hypothesis (falsified commercially, still useful scientifically)

> On one NVIDIA L4, for Qwen2.5-7B and `throughput-batch-8`, an exact Smid
> bundle can sustain ≥1.7× pinned tuned vLLM throughput at matched quality.

Best retained result: **≈0.356×** vLLM. The commercial product reading of this
hypothesis is retired ([ADR 0017](adr/0017-experimental-apache-oss.md),
[survey](research/commercial-relevance-survey.md)). The testbed keeps the
protocol so others can reproduce, attribute, or try a different contract.

## Non-goals for this tree

- Competing with vLLM/SGLang/TensorRT-LLM as a general serving product
- Multi-backend / non-CUDA portability as a launch promise
- Training, fine-tuning, or a model zoo
- Performance claims from microbenchmarks alone
- Design-partner sales or paid SLA support

## How to use the testbed

| Intent | Start here |
|---|---|
| Understand the pipeline | [ARCHITECTURE](ARCHITECTURE.md) |
| Run local checks | [Development](development/README.md) |
| Make or reject a speed claim | [EVALUATION](EVALUATION.md) |
| Decide what to optimize | [OPTIMIZATION](OPTIMIZATION.md) |
| Reproduce a GPU cell | `campaigns/` + [GPU operations](development/GPU-OPERATIONS.md) |
| See retained numbers | [STATUS](STATUS.md) |

Contributions that clarify measurement, shrink surface area, or make a
boundary more reusable are in scope. Contributions that add product narrative
without evidence are not.
