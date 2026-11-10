# Ecosystem utility

Smid’s contribution to the wider inference ecosystem is not a competing
server. It is a small set of **opinions** about dedicated deployments, plus
crates that make those opinions enforceable.

General engines must accept many models, shapes, and devices at run time.
Dedicated deployments often know the checkpoint, fine-tune, request envelope,
and GPU in advance. Smid spends that certainty *offline*: normalize the graph,
analyze immutable weights, select exact implementations, generate target
payloads, and package an auditable artifact.

Whether that specialization can beat a tuned general runtime on a given
protocol is an empirical question. On our retained Qwen2.5-7B / L4 /
batch-8 protocol it did **not** (≈0.356× vLLM). The libraries and measurement
contract remain useful regardless.

## Positioning

| Offer to the ecosystem | Explicit non-offer |
|---|---|
| Exact-by-default specialization pipeline | “Faster than vLLM out of the box” |
| Content-addressed `.smid` deployment boundary | Mutable model directories as the unit of deploy |
| Paired same-host eval pieces | Microbenchmark scoreboards |
| Attribution-before-kernels methodology | Kernel folklore as roadmap |
| Public negative results | Product narrative that ignores the ratio |
| Optional `ops/` reproduction harness | Managed inference / sales SLA |

## Opinions we are willing to defend

1. **Exactness is a first-class axis.** “Faster” that changes tokens is a
   different product. Approximation requires an explicit budget
   (`smid-selection`, `smid-eval`).
2. **Specialize offline for a known deployment.** Stable weights, shapes, and
   a GPU SKU justify ahead-of-time analysis and codegen (`smid-analysis`,
   `smid-codegen-cuda`, `.smid` in `smid-ir`).
3. **Artifacts must be auditable.** Content-addressed bundles and fail-closed
   capability manifests beat mutable directories (`smid-ir`).
4. **Measure before inventing kernels.** Paired same-host protocols and
   attribution gates beat folklore (`smid-bench`, [OPTIMIZATION](OPTIMIZATION.md)).
5. **Negative results are part of the interface.** The L4 / 1.7× thesis failed
   at ≈0.356×; that number stays public ([STATUS](STATUS.md)).

## Crates meant for reuse

Default `cargo check` / `cargo test` build only these packages.

| Crate | Utility |
|---|---|
| `smid-ir` | Typed IR + immutable `.smid` archive schema |
| `smid-ingest` | Safetensors → IR normalization |
| `smid-algorithms` / `smid-selection` | Exact-only candidate sets and selection |
| `smid-analysis` | Weight / structure evidence for offline decisions |
| `smid-codegen-cuda` | Target payloads for a known SM |
| `smid-codegen-cpu` | Reference / test lowering (not a launch target) |
| `smid-runtime` | Load bundle, schedule, serve OpenAI-compatible HTTP |
| `smid-eval` | Quality checks, component tags, replayable mismatch evidence |
| `smid-bench` | Paired throughput / quality harness pieces |
| `smid-component-tests` | Layer verifiers vs CPU reference |

Depend on these directly. Do **not** take a dependency on `ops/` crates unless
you intentionally want object storage, campaign orchestration, or Vast.

## What is out of scope for the pitch

- A faster drop-in replacement for vLLM / SGLang / TensorRT-LLM
- Multi-backend / non-CUDA compilation as a product promise
- Training, fine-tuning, or a model zoo
- Managed inference, forward-deployed sales, or SLA support
- Treating the Vast / Hetzner orchestrator as the core contribution

## How to engage

| You want… | Start here |
|---|---|
| To reuse boundaries as libraries | This page + [ARCHITECTURE](ARCHITECTURE.md) |
| To argue with the research questions | [GOALS](GOALS.md) |
| To reproduce or extend the measurement contract | [EVALUATION](EVALUATION.md), `smid-bench` / `smid-eval` |
| To run paid GPU cells | [ops/README](../ops/README.md) |
| Market / literature context for the OSS pivot | [research notes](research/) |
