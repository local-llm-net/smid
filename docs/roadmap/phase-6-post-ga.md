# Phase 6+ — Post-GA (months 19+, `v1.1+`)

After GA. The project's "where do we go from here?" phase. Each item is its own quarter or two of work; the phase isn't a single release but a series of v1.x releases.

## Themes

### Theme 1 — Architecture coverage

- **MoE** (Mixture-of-Experts) — DeepSeek-V3, Mixtral-style. Routing introduces non-trivial new IR patterns and a new selection problem (which experts get aggressive approximation, which stay exact).
- **SSM (Mamba)** — Different op set entirely; selective state-space scans. Worth doing if customers ask; otherwise post-v1.5.
- **Multimodal** — Vision tower + LLM. Mostly an ingestion problem.
- **Diffusion transformers** — Out of scope for v1.x; the workload shape is too different.

### Theme 2 — SKU coverage expansion

- **AMD MI300X / MI325X** — CDNA3 / HIP / Composable Kernels. The largest non-NVIDIA inference fleet (Microsoft, Meta, Oracle); ~3 quarters of work.
- **GB200 NVL72** rack-mode — Tensor-parallel-via-NVLink-switch as a single accelerator. Niche but high-margin (frontier-lab customers).
- **Grace standalone via hybrid mode** — Embeddings + sampling on Grace, transformer body on attached GPU.
- **AWS Graviton 5** when announced — same SVE2 backend extension.
- **Snapdragon X (Windows ARM)** — server / edge.
- **IBM Power10/11** — IBM customers.
- **RISC-V (Tenstorrent Ascalon-class)** — aspirational; loaner program.

### Theme 3 — Selection sophistication

- **ILP solver** for small subgraphs (`coin-or-cbc` or `highs`). Better quality assignment, longer compile time. Useful for production deployments where compile time amortises cleanly.
- **Learned policy** — train a policy network to propose algorithm assignments, validated by exact evaluation. Research-grade. Useful primarily where the cost model is mis-specified.

### Theme 4 — Algorithm library expansion

- **Architecture-specific catalogs** — MoE-aware routing approximations; SSM-state algorithms.
- **LoRA-aware specialization** if Phase 4's research milestone passed.
- **External contribution model** — open up the algorithm library to non-Neul contributors with a stability-of-interface guarantee.

### Theme 5 — Hosted offering

- **Hosted Smid as a service**. The "we run the compile pipeline for you" experiment. Pricing TBD; technical lift is moderate (the compiler can run remote; the customer hands us a checkpoint and gets back a binary URL).
- **Edge runtime** experiments (Apple Silicon production path, Snapdragon X). Significant ergonomic work.

## Per-lane snapshot (illustrative)

| Lane | Examples of post-GA work |
|---|---|
| A | MoE / SSM ingestion; long-context-specific paths; checkpoint-format fuzzing |
| B | MoE-aware routing; SSM-state algorithms; LoRA-aware specialization (if research passed); ILP solver; learned policy |
| C | MI300X (HIP / Composable Kernels); GB200 NVL72 rack-mode TP-via-NVLink-switch; Grace standalone via hybrid; Graviton 5; Snapdragon X; IBM Power |
| D | Hosted offering experiments; edge runtime experiments; external contribution model |

## Sequencing

We don't commit to an order pre-v1.0. The order will be customer-driven: whichever theme has paying-customer pull first goes next. Likely the order looks roughly like:

1. **MI300X.** Microsoft/Azure customers want it; ~3 quarters of work.
2. **MoE ingestion + algorithms.** DeepSeek-V3 + Mixtral are real workloads.
3. **GB200 NVL72.** Frontier labs.
4. **ILP solver / learned policy.** When customer pushes for last 10% of speedup.
5. **Edge / Apple Silicon production.** When a customer asks.
6. **Hosted offering.** Strategic decision.

## What we explicitly don't pursue

- **Diffusion transformers.** Different workload shape.
- **Training infrastructure.** Smid is inference-only forever.
- **Older NVIDIA generations** (V100, T4) — pre-Hopper compute is insufficient for modern LLMs; not commercially relevant.
- **Habana Gaudi, Cerebras, Groq, SambaNova.** Limited deployment; revisit only on customer pull.

## See also

- [phase-5-ga.md](phase-5-ga.md).
- [../00-vision.md](../00-vision.md) — what we're not doing list (some of which is Phase 6+ revisit territory).
- [../targets/](../targets/) — per-target docs.
