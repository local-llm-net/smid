# 05 — Algorithm Library

The algorithm library is the heart of Smid. Every operation in the IR has multiple implementations registered against it; the compiler's selection stage picks the cheapest one whose error model fits the per-tile budget. **Algorithmic substitution under calibrated error budgets is the headline capability**, not weight specialization or megakernel fusion (those compose with it).

## The `Algorithm` trait

Each algorithm declares a uniform interface:

```rust
// Illustrative — the canonical Rust definition lands in Phase 0 Lane B's first PR.
pub trait Algorithm {
    /// Which IR op this algorithm implements (matmul, softmax, attention-block, …).
    fn op_kind(&self) -> OpKind;

    /// Hard constraints on whether this algorithm can be considered.
    /// Examples: "tile must be ≥ 64×64", "weights must be non-negative",
    /// "requires SM_90+", "requires AMX-FP16".
    fn applicability(&self, op: &Op, ctx: &Context) -> Applicability;

    /// Target-specific cycle / throughput / bandwidth estimate.
    fn cost_model(&self, op: &Op, target: &Target) -> CostEstimate;

    /// Worst-case or distribution-dependent error vs. the exact algorithm,
    /// given the analyzed weight structure.
    fn error_model(&self, op: &Op, weights: &WeightAnalysis) -> ErrorEstimate;

    /// Fits the algorithm's parameters during analysis (e.g., trains the
    /// codebook for product-quantization matmul, fits the polynomial
    /// for approximate softmax).
    fn calibration_procedure(&self) -> CalibrationFn;

    /// Emits target-specific code.
    fn codegen(&self, op: &Op, target: &Target) -> CodegenOutput;
}

/// What `codegen` returns. Target-specific; the packaging stage links these blobs into the final `.smid` binary.
pub enum CodegenOutput {
    /// CUDA C source string, to be compiled by `nvcc` offline.
    CudaSource(String),
    /// Cranelift IR module (in-memory), to be compiled by Cranelift's JIT/AOT backend.
    CraneliftModule(cranelift_module::Module),
    /// Precompiled object file or cubin blob, ready to link.
    BinaryBlob(Vec<u8>),
}
```

The library is **extensible**. Adding a new algorithm requires implementing the trait and registering it; the compiler picks it up on the next run. Internal contribution model now; possibly external later, behind a stability-of-interface guarantee.

## v1 catalog

Each entry is tagged with target applicability (GPU / CPU / both) and exact-vs-approximate. Approximate variants come with calibrated error models; exact variants come with optimized cost models.

### Matmul

| Algorithm | Targets | Exact / Approx | Notes |
|---|---|---|---|
| Exact dense via cuBLASLt / MKL | GPU, CPU | exact | Baseline. Always available. |
| Exact dense weight-specialized | GPU, CPU | exact | Constant-folded, tile-shape-tuned. The "free" win from knowing the weights. |
| Sparse + low-rank decomposed | GPU, CPU | exact (within decomposition error budget) | `W ≈ S + UVᵀ`. Two skinny matmuls plus predicated sparse correction. |
| Maddness-style LUT | **CPU primary**; GPU is research spike | approx | Gather + add. Genuinely competitive with quantized GEMM on CPU. ⚠️ **Yellow flag:** No published GPU kernel exists; authors explicitly CPU-only. If GPU tensor-core GEMM outperforms, restrict to CPU-only. |
| Product-quantized weights with LUT lookup | GPU, CPU | approx | Codebook learned offline. ⚠️ **Primarily a bandwidth win** for decode-phase GEMV. GPU kernel path (gather + LUT) is unvalidated vs tensor-core GEMM for compute-bound prompt processing. Fallback: PQ-compressed storage + dequantize-to-FP16 for compute. |
| Outer-product low-rank | GPU, CPU | approx (rank-truncation error) | Useful when rank ≪ min(M, N). Common for attention output projections. |
| 2:4 structured sparse | GPU only | exact in the structured sense | Tensor-core path on Hopper+ supports it directly. |
| Block-sparse with predicated execution | GPU, CPU | exact in the block-mask sense | For tiles where the analysis finds large near-zero blocks. |

### Attention

The big differentiator. **Per-head selection** is a critical capability — most attention heads in trained transformers are doing boring things (sliding window, induction, copying) and don't need full softmax. The library lets us pick the cheapest algorithm per head independently.

| Algorithm | Targets | Exact / Approx | Notes |
|---|---|---|---|
| FlashAttention v3 | GPU | exact | The industry baseline on Hopper. Mandatory option. |
| FlashAttention CPU port | CPU (AVX-512 / AMX) | exact | Roughly the same algorithm; targeted for the CPU AMX backend. |
| Sliding-window attention | GPU, CPU | exact in the windowed regime | Triggered when calibration shows local-only behaviour for the head. |
| Linear / Performer | GPU, CPU | approx | Random-feature approximation of softmax kernel. ⚠️ **Risk:** Documented accuracy degradation on causal LM tasks (RACE Attention 2025). Empirical validation on causal LM mandatory before registration. |
| Linformer | GPU, CPU | approx | Low-rank projection of sequence dimension. ⚠️ **Cannot handle autoregressive/causal decoding.** Restrict to non-causal contexts or exclude. |
| LSH attention (Reformer-style) | GPU, CPU | approx | For very long contexts where softmax is dominated by a few keys. ⚠️ **Risk:** Non-differentiable hard hashing; lacks formal error guarantees. Empirical validation mandatory before registration. |
| Grouped / clustered attention | GPU, CPU | approx | When keys cluster per head. |

### Softmax

| Algorithm | Targets | Exact / Approx | Notes |
|---|---|---|---|
| Exact fp32 | GPU, CPU | exact | Baseline. |
| Exact fp16 with fp32 accumulator | GPU, CPU | exact | Default for dense paths. |
| Polynomial approximation | GPU, CPU | approx | Full polynomial attention kernels (PolySketchFormer-style). ⚠️ **Not** a simple polynomial approximation of softmax inside FlashAttention — that technique is unvalidated in the literature. |
| LUT-based exp + exact normalization | GPU, CPU | approx | When input range is bounded. |
| Hierarchical softmax | GPU, CPU | approx | Output-layer only; vocab clustered. |

### Sampling

| Algorithm | Targets | Exact / Approx | Notes |
|---|---|---|---|
| Exact top-k via partial sort | GPU, CPU | exact | Baseline. |
| Approximate top-k via Misra-Gries sketch | GPU, CPU | approx | O(k) memory, O(V) time. |
| LSH-based top-p | GPU, CPU | approx | Locality-sensitive hash on the logit vector. |
| Speculative decoding | GPU, CPU | exact in expectation | Cheap approximate "draft" model verified by the exact target. |

### Normalization

| Algorithm | Targets | Exact / Approx | Notes |
|---|---|---|---|
| Exact RMSNorm / LayerNorm | GPU, CPU | exact | Baseline. |
| Approximate inverse sqrt | **CPU-favoured** | approx | Quake-style trick + Newton refinement. ⚠️ Native `rsqrt` on GPU is likely faster or equivalent; expected GPU speedup < 2%. |
| Fused-into-prior-matmul norm | GPU, CPU | exact | When the preceding matmul's output is consumed only by norm + nonlinearity. |

### Element-wise nonlinearities

| Algorithm | Targets | Exact / Approx | Notes |
|---|---|---|---|
| Exact (math library) | GPU, CPU | exact | Baseline. |
| Polynomial approximation, per-op-tuned | GPU, CPU | approx | Coefficients fitted on calibration. |
| LUT-based | GPU, CPU | approx | When input range is bounded. |

### RoPE / positional encoding

Sin/cos tables are precomputed at ingestion time and stored as weight refs. There is no runtime trigonometry. This is just "stop being silly" rather than a real algorithm class.

## How selection uses this

For each op in the IR:

1. The **applicability** filter narrows the candidate set (drop algorithms whose hard constraints aren't met).
2. The **cost model** ranks the remainder by predicted execution cost on the target.
3. Walk in order of cheapest cost; the first algorithm whose **error model** fits the per-tile budget wins.
4. Call **calibration_procedure** to fit the algorithm's parameters (e.g., learn the LUT codebook).
5. Emit the algorithm's **codegen** output into the compiled binary.

If none of the candidates fits the budget, selection backtracks: tighten the budget locally, try again. If still no match, the global error budget didn't have headroom and we surface that to the user.

See [06-selection.md](06-selection.md) for the full optimization formulation.

## Adding new algorithms

The lifecycle for a new algorithm contribution:

1. Implement the `Algorithm` trait in a new module under `crates/algorithms/<algo-name>/`.
2. Register it via inventory (compile-time discovery; no runtime config).
3. Provide unit tests proving the error model is conservative (algorithm's actual error never exceeds its declared error).
4. Provide a calibration test on a stock model (Llama-3-8B) showing the algorithm wins on at least one operation kind.
5. PR with benchmark numbers vs. existing alternatives.

The error-model honesty test is the load-bearing one. **An algorithm that lies about its error invalidates the per-tile budget**, which propagates to bad selections and quality regressions. We test this with random perturbation harnesses; an algorithm that fails the conservative-error check is rejected.

## Out of v1 scope

- Algorithms specific to **MoE** routing — v1.1+.
- Algorithms specific to **state-space models** (Mamba) — v1.1+.
- Algorithms that require runtime kernel autotuning (NVRTC) — Smid is AOT; autotuning is a different shape.
- Algorithms that require online learning — we compile; we don't continuously train.

## Why this layer is the moat

cuBLAS can't do this — it's parametric over inputs. TensorRT-LLM can do small pieces (mostly quantization) but not the algorithm-class substitution. vLLM's abstractions are at the wrong level (per-op, not per-tile, and not algorithm-aware). The composer that does this — algorithm trait + cost / error / applicability / calibration / codegen — is what no one has built productionally. The first one wins inference for the next decade.
