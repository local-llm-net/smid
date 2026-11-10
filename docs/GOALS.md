# Research goals

Smid is a **research library workspace** (and optional lab) for stating,
measuring, and falsifying hypotheses about dedicated LLM deployment
compilation.

The ecosystem pitch is the **opinions and crate boundaries**, not a throughput
product. See [ECOSYSTEM](ECOSYSTEM.md).

## What we are trying to learn

1. **Ahead-of-time specialization.** For a pinned checkpoint, workload, and GPU
   SKU, can offline analysis/codegen beat a strong general runtime under an
   **exact** quality contract?
2. **Exactness as infrastructure.** Can selection, archives, and eval make
   “no silent token changes” enforceable rather than aspirational?
3. **Evidence-carrying deployments.** Can a `.smid` bundle carry enough
   identity (hashes, capabilities, selection summary, policy) to be audited?
4. **Attribution before invention.** Can we refuse kernel work until ≥90% of
   wall time is named?

## Working hypothesis (commercially retired, scientifically retained)

> On one NVIDIA L4, for Qwen2.5-7B and `throughput-batch-8`, an exact Smid
> bundle sustains ≥1.7× pinned tuned vLLM at matched quality.

Best retained result: **≈0.356×**. Product reading: retired. Protocol: kept for
reproduction and attribution ([STATUS](STATUS.md)).

## Non-goals

- Competing with vLLM/SGLang as a general serving product
- Multi-backend portability as a promise
- Training / fine-tuning / model zoo
- Microbenchmark-only performance claims
- Treating `ops/` paid automation as the core contribution

## Where to work

| Intent | Place |
|---|---|
| Reuse opinions as libraries | root `crates/` + [ECOSYSTEM](ECOSYSTEM.md) |
| Understand the pipeline | [ARCHITECTURE](ARCHITECTURE.md) |
| Change the measurement contract | [EVALUATION](EVALUATION.md) |
| Paid GPU reproduction | [`ops/`](../ops/README.md) (opt-in packages) |
