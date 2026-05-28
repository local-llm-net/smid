# 00 — Vision

## The thesis

Modern inference stacks treat each operation as parametric over arbitrary inputs and each weight tensor as opaque. They *have* to: TensorRT-LLM, vLLM, SGLang, llama.cpp are all general-purpose runtimes that need to serve any checkpoint a user throws at them. Generality has a cost — and at the scale at which production LLMs run, that cost is **3–5× more dollars per million tokens than the hardware can deliver** for a known-fixed model.

For a deployed model, none of the things that motivate generality are true:

- **Shapes are fixed.** Hidden size, head count, vocab size, max sequence length, batch size are all known.
- **Weights are fixed.** Every value in every tensor is a concrete number, not a placeholder.
- **Hardware is fixed.** A deployment lives on a specific GPU SKU with a specific memory configuration on a specific cloud.
- **Compile budget is unlimited.** Inference systems get re-deployed weekly at most; spending hours of compile time once is fine.

Smid is what you build when you take all four of those facts seriously.

## What changes

### 1. Weights stop being opaque

Every weight tensor has discoverable structure:

- Block-level zero / near-zero regions.
- Effective rank (most attention projection matrices have effective rank well below their nominal dimension).
- Value clustering (a small codebook approximates a tile within ε for some choice of ε).
- Sparse + low-rank decomposition (`W ≈ S + UVᵀ` with bounded sparsity).
- Heavy-tailed outliers that quantization typically clobbers.

Smid runs an offline analysis pass that produces a **per-tile sensitivity map** — the gradient (and optionally the Hessian) of output quality with respect to each weight tile, computed on a calibration set. High-sensitivity tiles get tight error budgets; low-sensitivity tiles get loose ones. Aggressive approximation gets routed to the tiles that can absorb it.

### 2. Algorithms stop being unique

Each operation in the IR has multiple implementations registered against it. Matmul has at least a dozen (cuBLASLt exact, weight-specialized constant-folded, sparse + low-rank decomposed, Maddness-style LUT, product-quantized with table lookup, outer-product low-rank, 2:4 structured sparse on tensor cores, block-sparse predicated). Attention has half a dozen (FlashAttention v3, sliding-window, linear / Performer, LSH, grouped/clustered — with **per-head selection** because most attention heads in trained transformers are doing boring things and don't need full softmax). Softmax, sampling, normalization, element-wise nonlinearities all have exact and approximate variants.

The compiler picks, per-tile, the cheapest algorithm whose output matches the exact version within the per-tile error budget. This is the headline capability — not weight specialization, not megakernel fusion. **Algorithmic substitution under calibrated error budgets** is what closes the cost-per-token gap.

### 3. Kernels stop being separate

Once selection has shrunk per-tile work enough that bandwidth dominates compute (which it does for almost everything in modern decode), fusing adjacent ops into one kernel becomes the next-largest win. Megakernel fusion is the limit: an entire transformer block compiled to a single kernel with weights baked in as constants and activations never touching HBM/RAM during the fused region.

### 4. The output is a binary

The final artifact is a single `.smid` file containing compiled code (cubin or ELF), packed weights / codebooks / low-rank factors / sparse masks in the format the code expects, model metadata, the tokenizer, and a quality fingerprint for runtime re-validation. The runtime is a thin Rust process that mmap-loads the binary and exposes an OpenAI-compatible HTTP API. All meaningful decisions happen at compile time.

## Why now

Three things have to be true at once:

1. **The literature exists.** Maddness (Blalock & Guttag 2021), Bolt, Performer, Linformer, SpQR, Reformer, FlashAttention, learned product quantization — the approximate-algorithms toolkit is mature in NeurIPS / SODA / MICRO / ASPLOS papers, but it lives in different rooms than the LLM-serving people. The composer is what's missing.
2. **The economics work.** A serving stack at scale is paying $0.20–$2.00 per million tokens. A 3× reduction is the difference between a hardware-rich AI lab being profitable and breaking even. Customers are hunting for this gap.
3. **The hardware is stable enough.** H100/H200 are production workhorses through 2026; B200 and GB200 NVL72 ramp through 2026–2027 but follow the same NVIDIA-tensor-core grammar with new shapes. Modern x86 has had AMX for three years. The target abstraction is buildable.

## What we're not doing

- **Training.** Smid is inference-only. No backward pass, no optimizer, no checkpointing during execution.
- **Quantization-aware training.** We accept any quantized checkpoint but don't produce them.
- **Architecture search.** We compile what we're given.
- **Federated / distributed training infrastructure.**
- **Multi-tenant isolation beyond what the OS provides.** Customers run their own Smid instances.

In v1 specifically, we are also not doing:

- **Mixture-of-Experts**, state-space models (Mamba), or diffusion-transformer architectures. v1.1+.
- **Apple Silicon as a production target.** Local-dev only.
- **AMD MI300X.** ROCm work is real but tractable; v1.1.
- **Edge / on-device.** v1.1+ direction.

## What success looks like

- v0.1 (month 3): Smid binary on H100 matching TensorRT-LLM ±10% on Llama-3-8B at exact quality.[^1]
- v0.2 (month 6): 1.5–2× over TensorRT-LLM at exact quality.
- v0.3 (month 9): 3× over TensorRT-LLM at <1% MMLU regression.
- v0.4 (month 12): 5× over llama.cpp on Granite Rapids; CPU coverage live across AMX, Zen AVX-512, and SVE2.
- v0.5 (month 15): Pinned-base LoRA in production; tenant deployments live.
- v1.0 (month 18): GA. Public docs. Customer onboarding.

[^1]: TRT-LLM comparison is the *aspirational target*. Practical Phase 0 comparison runs against vLLM + SGLang because TRT-LLM's engine-build step is heavyweight; TRT-LLM enters the active baseline set in Phase 1. See [`roadmap/phase-0-foundation.md`](roadmap/phase-0-foundation.md).

**Version/phase offset:** Version numbers start at v0.1 for Phase 0. Phase N corresponds to v0.(N+1).

The lead metric externally is **$/M tokens at production load**. Throughput, latency, quality, and binary size are tracked but secondary.

## Scope deltas from earlier drafts

This vision overrules a few specific things from the v0.1 spec drafts that were superseded during planning:

- **CPU coverage was originally "Sapphire Rapids+ primary, Genoa+ secondary, ARM is roadmap."** It is now broad from v0.4: AMX (Intel Granite/Sapphire/Emerald), Zen AVX-512 (AMD Turin/Genoa/Bergamo), and SVE2 (AWS Graviton 3/4) ship in parallel as primary CPU backends. Apple M-series is dev-only. The cost is real — Lane C in Phase 3 splits into three backend sub-teams — and is captured in [risks.md](risks.md).
- **Benchmark baselines were "TensorRT-LLM and vLLM."** SGLang is added as a third GPU baseline. CPU baseline remains llama.cpp. All four ship as pinned versioned Docker images and are run continuously, not just at evaluation milestones. See [13-benchmarks.md](13-benchmarks.md).

## Naming

"Smid" is Old Norse / Norwegian / Swedish for forge or smith. The metaphor is the AOT pipeline: raw material (frozen checkpoint) goes into the forge, the smith works it (analysis, approximation, specialization), and a finished tool (inference binary) comes out. See [naming.md](naming.md).
