# 01 — Architecture

Smid is a five-stage AOT pipeline plus a thin runtime. Stages 1–4 are the offline compiler. Stage 5 produces the deployable artifact. The runtime loads the artifact and serves traffic.

```mermaid
flowchart TD
    A[Frozen Model Checkpoint] --> B[1. Ingestion]
    B --> C[2. Analysis]
    C --> D[3. Selection]
    D --> E[4. Compilation]
    E --> F[5. Packaging]
    F --> G[(.smid binary)]
    G --> H[Runtime]
    H --> I[OpenAI-compatible API]

    subgraph Offline
        B
        C
        D
        E
        F
    end

    subgraph Online
        H
        I
    end
```

## Stage-by-stage

### 1. Ingestion — [docs/03-ingestion.md](03-ingestion.md)

**In:** checkpoint (`.pt`, safetensors, GGUF), tokenizer, model config, optional architecture hint.
**Out:** Smid IR — a typed dataflow graph where nodes are operations annotated with shape, dtype, and weight references; edges carry tensor metadata.

The IR is the single source of truth for downstream stages. It's expressive enough to represent every operation in a modern transformer (decoder-only LLMs in v1; encoder-decoder, MoE, SSM in roadmap) and stable enough that the algorithm library can target it without referring to upstream framework concepts. See [02-ir.md](02-ir.md) for the spec.

### 2. Analysis — [docs/04-analysis.md](04-analysis.md)

**In:** Smid IR + a calibration set.
**Out:** an *analysis bundle* — per-tensor weight-structure data and per-tile sensitivity scores.

Two halves run independently:

- **Weight-structure analysis** is per-tensor and target-independent: low-rank decompositions, codebooks, sparse + outlier separations, per-tile rank and conditioning. Expensive (multi-hour for a 70B model), embarrassingly parallel, and cacheable by checkpoint hash.
- **Sensitivity analysis** is per-op and (target-independent at this stage): how much does perturbing each tile actually move output quality? Three methods in increasing order of cost — gradient, Hessian, empirical. v1 uses gradient by default with empirical refinement on the top-k sensitive tiles.

The output is a **per-tile error budget** — high-sensitivity tiles get tight budgets, low-sensitivity tiles get loose ones, and the aggregate is constrained to a global quality target the user picks (e.g., "≤0.5% MMLU drop").

### 3. Selection — [docs/06-selection.md](06-selection.md)

**In:** analysis bundle + algorithm library.
**Out:** an *annotated graph* — IR with concrete algorithm choices per node — plus the parameters those algorithms need (codebooks, low-rank factors, polynomial coefficients, sparse masks).

This is the constrained optimization that closes the cost gap:

```
minimize:    total_cost(graph)
subject to:  per-op error ≤ per-op budget
             global quality ≥ target
             applicability constraints satisfied
```

Discrete optimization over algorithm choices per op. The solver evolves over iterations, not project versions: the first iteration (Phase 2 / `v0.3`) is greedy with backtracking; the second (Phase 6+ post-GA) escalates small subgraphs to ILP; the third (research-grade) is a learned policy.

### 4. Compilation — [docs/07-compilation.md](07-compilation.md)

**In:** annotated graph.
**Out:** target-specific code (cubin / `.o`) plus packed data.

Three sub-stages run as a joint pass because their decisions interact:

- **Scheduling** — execution order, memory layout, tiling. GPU: thread/block/warp partitioning, shared memory, register pressure. CPU: thread parallelism, NUMA placement, AVX-512/AMX register usage, cache-aware tile sizes.
- **Fusion** — merge adjacent ops where the algorithm choices permit it. Megakernel fusion is the limit.
- **Code generation** — GPU via `nvcc` invoked on Smid-generated `.cu` files (CUTLASS templates as starting points); CPU via Cranelift v0 with `clang -O3 -march=native` escalation for AMX / AVX-512 hot kernels.

The compiler is **target-parameterized**: same scheduling and fusion logic, different lowering passes. Roughly 70% of compiler code is shared, 30% is per-target.

### 5. Packaging — [docs/09-storage.md](09-storage.md)

**In:** compiled code + packed data + metadata.
**Out:** a `.smid` binary.

A `.smid` file is an rkyv-archived structure containing:

- Compiled code section (cubin or ELF, possibly both for hybrid CPU+GPU deployment)
- Packed weights / codebooks / low-rank factors / sparse masks in the format the code expects
- Model metadata
- Tokenizer
- Quality fingerprint (calibration set + expected outputs, for runtime re-validation)

Mmap-friendly. Versioned. Content-addressed by its constituent inputs.

### Runtime — [docs/08-runtime.md](08-runtime.md)

A Rust process built on `axum` + `tokio`. It memory-maps the binary, exposes the OpenAI-compatible API, manages a paged KV cache (vLLM-style), handles continuous batching, and streams tokens to clients. All optimization decisions happened at compile time. The runtime's job is dispatch, batching, observability, and quality-fingerprint validation on demand.

## Target parameterization

Same compile pipeline, different algorithm libraries and code generators per target. The same model compiled for GPU and CPU produces *different binaries* with *different algorithm choices*. The calibration and analysis bundle is shared (target-independent); selection and downstream stages diverge.

A "hybrid" deployment mode — embeddings + sampling on CPU, transformer body on GPU — is in scope for **v1.0** (Phase 5 Lane C). See [docs/targets/README.md](targets/README.md).

## Offline vs. runtime

| Concern | When | Why |
|---|---|---|
| Checkpoint parsing | offline | Once per checkpoint version |
| Weight-structure analysis | offline (cacheable) | Multi-hour; same checkpoint → same result |
| Sensitivity analysis | offline (cacheable) | Calibration-set-bound; same inputs → same result |
| Algorithm selection | offline | Combinatorial; needs full visibility |
| Scheduling + fusion + codegen | offline | Target-specific; needs full graph |
| Token generation | runtime | This is what the binary does |
| KV cache management | runtime | Per-request state |
| Continuous batching | runtime | Per-request scheduling |
| Quality fingerprint check | on-demand | Sanity / regression detection |

The intentional asymmetry: **all design decisions live in the offline pipeline**. The runtime is dumb on purpose — easy to audit, fast to start, hard to subtly break.
