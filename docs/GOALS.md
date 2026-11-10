# Research goals

Smid exists so hypotheses about **dedicated LLM deployment compilation** can
be stated, measured, and falsified in public — as libraries, not as a
throughput product.

The ecosystem pitch is the **opinions and crate boundaries**
([ECOSYSTEM](ECOSYSTEM.md)). Serving markets are already owned by general
runtimes and platforms.

## Questions

1. **Ahead-of-time specialization.** For a pinned checkpoint, workload, and
   GPU SKU, can offline analysis and codegen beat a strong general runtime
   under an **exact** quality contract?
2. **Exactness as infrastructure.** Can selection, archives, and eval make
   “no silent token changes” enforceable rather than aspirational?
3. **Evidence-carrying deployments.** Can a `.smid` bundle carry enough
   identity (hashes, capabilities, selection summary, policy) to be audited?
4. **Attribution before invention.** Can we refuse kernel work until ≥90% of
   end-to-end wall time is named?

## Working hypothesis (product reading retired)

> On one NVIDIA L4, for Qwen2.5-7B and `throughput-batch-8`, an exact Smid
> bundle sustains ≥1.7× pinned tuned vLLM at matched quality.

| Reading | Status |
|---|---|
| Commercial / product gate | **Retired** — best retained ≈0.356× |
| Scientific protocol | **Retained** — for reproduction and attribution |

Evidence table: [STATUS](STATUS.md). Market context:
[commercial relevance survey](research/commercial-relevance-survey.md).

## Non-goals

- Competing with vLLM / SGLang / TensorRT-LLM as a general serving product
- Multi-backend portability as a promise
- Training, fine-tuning, or a model zoo
- Performance claims from microbenchmarks alone
- Treating `ops/` paid automation as the core contribution
- Design-partner sales or SLA support

## Where to work

| Intent | Place |
|---|---|
| Reuse opinions as libraries | `crates/` + [ECOSYSTEM](ECOSYSTEM.md) |
| Understand the pipeline | [ARCHITECTURE](ARCHITECTURE.md) |
| Change the measurement contract | [EVALUATION](EVALUATION.md) |
| Attribution discipline | [OPTIMIZATION](OPTIMIZATION.md) |
| Paid GPU reproduction | [ops/](../ops/README.md) (opt-in packages) |
