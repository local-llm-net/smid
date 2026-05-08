# Smid

**Specification — Weight-Aware Inference Compiler & Runtime**

*Internal engineering document, Neul Labs*
*Version 0.1*

---

## 1. Vision

Smid is an AOT compiler and runtime that takes a frozen model checkpoint and a target hardware SKU and emits a specialized inference binary. The output is not "code + weights" — it is a single self-contained artifact in which the model has been compiled, structurally analyzed, approximated where calibration permits, fused, and code-generated for *this specific deployment*.

The thesis: current inference stacks (TensorRT-LLM, vLLM, llama.cpp) leave 3–5× cost-per-token on the table because they treat each operation as parametric over arbitrary inputs and each weight tensor as opaque. For a deployed model, neither is true. Shapes are fixed, weights are fixed, hardware is fixed, and compile budget is unlimited. Specializing on all of that — and substituting approximate algorithms wherever calibration shows it's safe — closes that gap.

Smid targets two execution environments as co-equal first-class citizens: NVIDIA GPUs (H100/H200/B200 initial, A100 secondary) and modern x86 CPUs (Sapphire Rapids+, Genoa+, with AVX-512 and AMX). ARM (Graviton, Apple Silicon) is roadmap, not v1. The framework is target-parameterized rather than unified: same calibration and analysis infrastructure, different algorithm libraries, separate code generators.

---

## 2. Architecture Overview

Five-stage pipeline:

```
[Frozen Model Checkpoint]
        ↓
[1. Ingestion]   parse checkpoint, extract graph, normalize ops
        ↓
[2. Analysis]    weight structure + per-tile sensitivity
        ↓
[3. Selection]   per-op algorithm choice under error budget
        ↓
[4. Compilation] schedule, fuse, codegen
        ↓
[5. Packaging]   link runtime, produce binary
        ↓
[Smid Binary]
        ↓
[Runtime]        load, serve, observe
```

Stages 1–4 are the offline AOT compiler. Stage 5 produces the deployable artifact. Runtime is a thin server that loads the binary and exposes an OpenAI-compatible API. All meaningful decisions happen at compile time.

---

## 3. Component Specifications

### 3.1 Ingestion

**Inputs:** checkpoint (PyTorch `.pt`, SafeTensors, GGUF), tokenizer, model config, optional architecture hint.

**Output:** Smid IR — a typed dataflow graph where nodes are operations annotated with shape, dtype, and weight references; edges carry tensor metadata.

Smid IR is the single source of truth for downstream stages. It must be expressive enough to represent every operation in modern transformer architectures (decoder-only LLMs in v1; encoder-decoder, MoE, SSM in roadmap) and stable enough that the algorithm library can target it without referring to upstream framework concepts.

**Key design decisions:**

- IR is functional, SSA-form, with explicit memory ops.
- Weights are first-class IR objects with content-addressable hashes — analysis results cache across recompiles of the same checkpoint.
- Shapes are fully concrete at this stage. No symbolic dimensions except batch and sequence length.
- Op set is small and orthogonal: `matmul`, `contract`, `softmax`, `norm`, `elementwise` (parameterized), `gather`, `reduce`, `kv_read`, `kv_write`, `sample`. Higher-level ops (attention, MLP block) decompose into these.
- IR is serializable; analysis bundles reference IR by hash.

### 3.2 Analysis

The analysis stage runs offline, once per checkpoint+target pair, and produces an *analysis bundle* that drives all downstream decisions. Two halves: weight-structure analysis (per-tensor, target-independent) and sensitivity analysis (per-op, target-independent at this stage).

#### Weight-structure analysis

For each weight tensor and each tile within it, decompose into discoverable structure:

- Block-level zero / near-zero regions
- Effective rank via SVD (post-hoc low-rank detection)
- Value clustering — distinct values, codebook size needed for ε-approximation at varying ε
- Sparse + low-rank decomposition: W ≈ S + UVᵀ with bounded sparsity
- Outlier identification — heavy-tailed values that quantization typically clobbers
- Per-tile rank, conditioning, value distribution

Expensive (multi-hour for a 70B model) but cacheable and embarrassingly parallel. Output is a structured artifact keyed by weight hash.

#### Sensitivity analysis

Run the model on a calibration set; measure how perturbations to each weight tile and each activation propagate to the output. Methods, in order of cost:

1. **Gradient-based** (cheap, approximate): backward pass on a quality loss, gradient magnitude per tile.
2. **Hessian-based** (expensive, accurate): diagonal Hessian approximation per tile, captures second-order effects.
3. **Empirical** (most accurate, most expensive): inject perturbations per tile, measure output divergence directly.

v1 uses (1) by default with a (3) refinement pass on the top-k highest-sensitivity tiles for confidence.

**Output:** per-tile error budget. High-sensitivity tiles get tight budgets; low-sensitivity tiles get loose ones. Aggregate budget across all tiles is constrained to a global quality target the user specifies (e.g., "≤0.5% accuracy drop on MMLU").

The calibration set is provided by the user. We supply defaults (curated mix of MMLU, HellaSwag, GSM8K, HumanEval, MT-Bench) and tooling to construct calibration sets from production traffic samples. Calibration set quality is critical and must not become a default-everyone-uses; the documentation must aggressively push users toward domain-specific calibration.

### 3.3 Algorithm Library

The heart of Smid. Every operation in the IR has multiple implementations registered against it. Each implementation declares:

```rust
trait Algorithm {
    fn op_kind(&self) -> OpKind;
    fn applicability(&self, op: &Op, ctx: &Context) -> Applicability;
    fn cost_model(&self, op: &Op, target: &Target) -> CostEstimate;
    fn error_model(&self, op: &Op, weights: &WeightAnalysis) -> ErrorEstimate;
    fn calibration_procedure(&self) -> CalibrationFn;
    fn codegen(&self, op: &Op, target: &Target) -> CodegenOutput;
}
```

- `applicability` — hard constraint (e.g., "tile must be ≥64×64", "weights must be non-negative")
- `cost_model` — target-specific cycle/throughput estimate
- `error_model` — worst-case or distribution-dependent error vs. exact, given analyzed weight structure
- `calibration_procedure` — fits the algorithm's parameters during analysis (e.g., trains the codebook for product-quantization matmul)
- `codegen` — emits target-specific code

The library is extensible. Adding a new algorithm requires implementing the trait and registering it; the compiler will start considering it on the next run.

#### Initial library content (v1)

**Matmul:**

- Exact dense — cuBLAS / MKL fallback (baseline)
- Exact dense weight-specialized — constant-folded, tile-shape-tuned
- Sparse + low-rank decomposed — runs as two skinny matmuls plus predicated sparse correction
- Maddness-style LUT — CPU-favored, gather + add
- Product-quantized weights with LUT lookup — works on both targets, more competitive on CPU
- Outer-product low-rank — when rank ≪ min(M, N)
- 2:4 structured sparse — GPU tensor cores
- Block-sparse with predicated execution

**Attention:**

- FlashAttention v3 — exact, GPU
- FlashAttention CPU-port — exact, AVX-512
- Sliding window attention — when calibration shows local-only behavior per head
- Linear attention (Performer-style) — when softmax is well-approximated by random features
- LSH attention (Reformer-style) — for very long contexts
- Grouped/clustered attention — when keys cluster per head
- **Per-head algorithm selection**: each head independently picks the cheapest algorithm matching its calibration. This is a critical capability — most attention heads in trained transformers are doing boring things (sliding window, induction, copying) and don't need full softmax.

**Softmax:**

- Exact fp32
- Exact fp16 with fp32 accumulator
- Polynomial approximation — degree 3, 5, 7
- LUT-based exp + exact normalization
- Hierarchical softmax — output layer only

**Sampling:**

- Exact top-k via partial sort
- Approximate top-k via Misra-Gries sketch
- LSH-based top-p
- Speculative decoding (algorithm-level: cheap approximate model as draft, exact as verifier)

**Normalization:**

- Exact RMSNorm / LayerNorm
- Approximate inverse sqrt — Quake-style with Newton refinement
- Fused-into-prior-matmul norm — when applicable

**Element-wise nonlinearities:**

- Exact (math library)
- Polynomial approximation — per-op-tuned degree
- LUT-based — when input range is bounded

### 3.4 Selection

Given the analysis bundle and the algorithm library, selection solves a constrained optimization:

```
minimize:    total_cost(graph)
subject to:  per-op error ≤ per-op budget
             global quality ≥ target
             applicability constraints satisfied
```

Discrete optimization over algorithm choices per op. Combinatorial in graph size.

**v1: Greedy with backtracking.** Pick cheapest algorithm per op that satisfies local budget; validate global quality on calibration set; backtrack if violated. Fast, suboptimal, good enough for the first version.

**v2: ILP solver for small subgraphs**, greedy stitching across them. Better quality, longer compile time.

**v3: Learned policy** that proposes assignments, validated by exact evaluation. Research-grade.

Output: an *annotated graph* — IR with concrete algorithm choices per node — plus the parameters those algorithms need (codebooks, low-rank factors, polynomial coefficients, sparse masks).

### 3.5 Compilation

Three sub-stages, run as a joint pass because their decisions interact:

#### Scheduling

Given the annotated graph, decide execution order, memory layout, and tiling. Adapts ideas from Halide and Exo: schedule is separate from algorithm choice.

- **GPU:** thread/block/warp partitioning, shared memory usage, register pressure, occupancy.
- **CPU:** thread parallelism, NUMA placement, AVX-512/AMX register usage, cache-aware tile sizes.

#### Fusion

Merge adjacent ops where the algorithm choices permit it. Megakernel fusion is the limit — entire transformer block as one kernel, weights baked in as constants, activations never touching HBM/RAM during the fused region.

Fusion is profitable only after selection has shrunk per-tile work enough that bandwidth dominates compute. Selection and fusion must be aware of each other.

#### Code generation

- **GPU:** custom MLIR dialect → PTX. CUTLASS templates as a starting point but generate specialized variants. Tensor core utilization is mandatory for dense fp16/bf16 work.
- **CPU:** C++ with intrinsics → compile with clang. AVX-512 and AMX (where available) targeted directly; SSE/AVX2 fallback paths for older silicon.

The compiler is target-parameterized: same scheduling and fusion logic, different lowering passes. Estimate ~70% of compiler code shared, ~30% target-specific.

### 3.6 Packaging & Runtime

**Output of compilation:** Smid binary — a `.smid` file containing:

- Compiled code (CUDA cubin or x86 ELF, possibly both for hybrid deployment)
- Packed weights / codebooks / low-rank factors / sparse masks in the format the code expects
- Model metadata
- Tokenizer
- Quality fingerprint (calibration set + expected outputs, for runtime re-validation)

**Runtime** is a Rust process that:

- Memory-maps the binary
- Exposes OpenAI-compatible HTTP API
- Manages KV cache (paged, vLLM-style)
- Handles continuous batching
- Streams tokens to clients

The runtime is intentionally thin. All optimization decisions happened at compile time. Runtime's job is dispatch, batching, observability.

---

## 4. Target Specifications

### 4.1 GPU

**Primary:** H100, H200, B200. **Secondary:** A100. **Roadmap:** AMD MI300X.

Per-target tuning happens at compile time. An H100 binary doesn't run on an A100. Deliberate choice — we trade portability for specialization.

Key GPU-specific decisions:

- Tensor cores for all dense fp16/bf16/fp8 matmul above tile threshold
- CUDA cores for sparse, LUT, and predicated work
- Megakernel fusion targets per-SM register and SMEM budgets explicitly
- KV cache lives in HBM with paged layout
- Multi-GPU: tensor-parallel via NCCL primitives, communication scheduled by the compiler

### 4.2 CPU

**Primary:** Sapphire Rapids+ (Intel), Genoa+ (AMD). AVX-512 mandatory; AMX exploited where present.

Algorithmic choices skew differently on CPU:

- Maddness-style LUT matmul is genuinely competitive with quantized GEMM on CPU (great gather instructions, abundant L2)
- Cache-aware tiling matters more than register pressure
- Thread parallelism is per-token rather than per-tile (different concurrency model than GPU)
- KV cache lives in RAM; bandwidth limits decode hard

Per-socket NUMA awareness is mandatory. Multi-socket inference is treated like multi-GPU tensor parallel but with shared-memory rather than NCCL.

### 4.3 Cross-target considerations

The same model compiled for GPU and CPU produces different binaries with different algorithm choices. The calibration and analysis bundle is shared (target-independent). Selection and downstream stages diverge per target.

A "hybrid" deployment mode — embeddings + sampling on CPU, transformer body on GPU — is in scope for v1.1+, not v1.0.

---

## 5. LoRA Strategy

LoRA fundamentally violates Smid's "weights are constants" assumption. Three approaches, all supported with different tradeoffs:

### 5.1 Pinned-base mode

Designate a set of "LoRA-touchable" layers (typically all attention QKVO and FFN projections) and compile them with a constraint that prohibits algorithm choices that disturb additive low-rank deltas. No Maddness-style LUT replacement, no sparse+lowrank decomposition that conflicts with LoRA structure, no aggressive value-quantization on those layers.

Remaining layers (embeddings, layer norms, sometimes MLP up/down depending on config) get full Smid optimization.

LoRAs load and apply at runtime. **Speedup vs. baseline: 1.5–2×** (less than full Smid because the bulk of compute is in pinned layers).

### 5.2 Per-LoRA recompile

For tenant-pinned deployments where LoRAs change rarely, recompile the entire Smid binary per LoRA. Compile time: hours. Swap latency: minutes (binary load). **Speedup matches full Smid.**

The right answer for production deployments serving a fixed customer with their own fine-tune.

### 5.3 LoRA-aware specialization (research)

**Sensitivity test required.** The hypothesis: LoRA deltas are themselves low-rank and structured, and can be subjected to the same approximation framework as base weights. The merged matrix W + UVᵀ has analyzable structure that may differ from W's.

If W has been replaced by approximate algorithm A_W with error e_W, and we want to preserve quality after adding UVᵀ, we need combined error e_W + e_LoRA ≤ tolerance. Testable. If it holds for typical LoRAs in a target deployment, we pre-compile a "LoRA-aware" Smid binary that tolerates a class of LoRA perturbations.

Requires:

1. Sensitivity benchmark across realistic LoRAs (instruction-tuned, domain-tuned, style-tuned)
2. Empirical bounds on combined error
3. Calibration-set extension that includes LoRA-perturbed forward passes

**Decision for v1:** build pinned-base mode (definite), build per-LoRA recompile (definite), gate LoRA-aware specialization on the sensitivity benchmark results (research milestone after v0.5).

---

## 6. Evaluation Methodology

Baselines: TensorRT-LLM (GPU), vLLM (GPU), llama.cpp (CPU).

**Throughput:** tokens/sec at fixed quality target, varying batch size. Prefill and decode reported separately.

**Latency:** p50, p95, p99 time-to-first-token and inter-token latency.

**Quality:** model-specific evals (MMLU, GSM8K, HumanEval, MT-Bench) at the compiled quality target. Plus user-supplied custom evals for production deployments.

**Cost:** $/M tokens at production load patterns. Lead metric externally.

**Compile time and binary size:** tracked as ops cost, not headline metrics.

**Quality regression detection is mandatory.** Every Smid binary ships with a quality fingerprint. Runtime can re-validate against it on demand. If the fingerprint diverges in production, we want to know.

---

## 7. Roadmap

| Version | Months | Scope | Goal |
|---|---|---|---|
| v0.1 | 1–3 | IR, Llama ingestion, exact GPU compile, basic runtime | Match TensorRT-LLM ±10% on a 7B |
| v0.2 | 4–6 | Weight-structure analysis, exact weight-specialization, megakernel fusion | 1.5–2× over TensorRT-LLM at exact quality |
| v0.3 | 7–9 | Sensitivity analysis, approximate algorithm library, selection stage | 3× over TensorRT-LLM at <1% quality regression |
| v0.4 | 10–12 | CPU target — analysis pipeline, codegen, algorithm library | 5× over llama.cpp on Sapphire Rapids |
| v0.5 | 13–15 | Pinned-base LoRA, per-LoRA recompile, production hardening | Tenant deployments live |
| v1.0 | 16–18 | Public release, docs, customer onboarding, observability | GA |
| v1.1+ | 19+ | MoE, SSM (Mamba), ARM, LoRA-aware specialization | Post-GA |

---

## 8. Risks

**Calibration is fragile.** A bad calibration set produces a Smid binary that looks fine on benchmarks and fails on production traffic. *Mitigation:* production traffic sampling tooling, continuous re-validation in deployment, conservative default budgets.

**Algorithm library is permanently incomplete.** Models keep changing. New architectures (MoE, SSM, multimodal) need new algorithms. *Mitigation:* extensible library design, internal contribution model, possibly external later.

**Compile time becomes a bottleneck for iteration.** Multi-hour compiles slow the team's own development. *Mitigation:* aggressive caching (analysis bundle is content-addressed by checkpoint), incremental compilation when possible, dev-mode that uses exact-only fast path.

**NVIDIA is a moving target.** New GPUs (B200, future) have new primitives that change algorithm tradeoffs. *Mitigation:* target abstraction parameterized over hardware capabilities; new GPUs are config additions, not rewrites. Realistically, ~1 quarter of work per generation.

**LoRA-aware specialization may not be tractable.** If the sensitivity test reveals that LoRA perturbations break too many algorithm choices, we're stuck with pinned-base or per-LoRA recompile. Both are still valuable but the third option is the differentiator.

**Quality evals are inadequate.** Standard benchmarks miss the failure modes that matter in production. *Mitigation:* invest in custom-eval tooling for customer-specific quality measurement.

**Market timing.** TensorRT-LLM and vLLM are improving fast. The 3–5× gap may close to 1.5–2× by the time we ship v1. *Mitigation:* ship v0.2 fast — exact wins are real and immediate, don't wait for the full vision.

**Compounding errors across approximations.** Per-op error budgets assume errors don't compound pathologically across the graph. They sometimes do. *Mitigation:* global validation on calibration set is mandatory after selection; backtracking is mandatory if global quality fails despite local budgets being met.

---

## 9. Naming

**Smid** — Old Norse / Norwegian / Swedish for "forge" or "smith."

The metaphor: raw material (frozen model) goes into the forge, the smith works it (analysis, approximation, specialization), finished tool (inference binary) comes out. Connotes craft, durability, irreversibility of the AOT process.

Fits the existing portfolio aesthetic (neul, skelf, grite, brat, kvorum, grund, tråd, kontor): four letters, hard consonants, Nordic root.

**Alternates considered:**

- *Korn* (kernel/grain) — direct mapping to GPU kernels, but has metal-band association
- *Glød* (ember/glow) — heat metaphor for compute, but harder to type
- *Vass* (sharp) — captures sharpening of models, but less distinctive
- *Slank* (slim/lean) — captures compression, but feels diminutive

If naming is contested, the codename for the project is `smid-rs` and the product can be renamed at v1.0 launch without disrupting development.

---

## Appendix A: Open Questions

These need decisions before v0.1 work begins in earnest:

1. **MLIR vs. custom IR for compiler middle.** MLIR is well-supported but heavy. Custom IR is lighter but reinvents wheels. Lean toward MLIR with a custom dialect, but worth a spike.

2. **Rust vs. C++ for compiler.** Runtime is Rust, no question. Compiler is debatable — MLIR's natural language is C++. Recommend Rust frontend + analysis, C++ for MLIR integration, Rust for codegen orchestration.

3. **First model target.** Llama 3 8B is the obvious smoke test. Llama 3 70B is the obvious "this is real" target. Mistral / Qwen / DeepSeek as v0.3 stretch goals.

4. **Calibration set distribution model.** Do we ship pre-built calibration sets with the binary, or require users to provide them? Recommend: ship defaults, push users hard toward domain-specific via tooling.

5. **License model.** Smid is a moat. Open core (compiler open, runtime open, advanced algorithms closed)? Fully closed? Open with commercial license? Strategic decision; defer until we know what we have.

## Appendix B: Out of Scope (v1)

- Training. Smid is inference-only. No backward pass, no optimizer, no checkpointing during execution.
- Quantization-aware training. We accept any quantized checkpoint but don't produce them.
- Model architecture search. We compile what we're given.
- Federated / distributed training infrastructure.
- Multi-tenant isolation beyond what the OS provides. (Customers run their own Smid instances.)
