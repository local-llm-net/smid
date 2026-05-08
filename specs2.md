Now you're at the actual bleeding edge, and this is where the framework gets philosophically interesting. Once you allow approximation, weight-aware specialization stops being just "find the structure that's already there" and becomes "find the structure that's *almost* there and round to it." The search space explodes, but so do the wins.

## The approximation layer in the framework

Slot it in between Layer 1 (analysis) and Layer 2 (schedule synthesis) as a new layer that does *lossy* structural transformation under an error budget.

The key idea is that you don't pick one approximation globally — you pick approximations *per tile*, conditioned on how much that tile's error propagates to the final output. Some weight tiles are in attention output projections that get summed over heads and tolerate enormous noise. Others are in layer norms or residual paths where small errors compound across depth. The framework needs a sensitivity map — essentially the gradient of output quality with respect to each weight tile, computed once on a calibration set — and uses that to allocate an error budget per tile. High-sensitivity tiles get exact (or near-exact) computation; low-sensitivity tiles get aggressive approximation.

This is the right abstraction because it turns "approximate inference" from a model-level decision (do I quantize to INT4?) into a tile-level optimization problem (this tile gets a rank-8 approximation, that tile gets a 16-entry LUT, this other tile stays fp8). Most current quantization work operates at layer granularity at best, often whole-model granularity. Tile granularity is where the ceiling is.

## The approximation techniques worth integrating

**Low-rank approximation of weight tiles.** Most attention projection matrices in trained transformers have effective rank that's a small fraction of their nominal dimension — often 30–60% for QKV, less for output projections. SVD the tile, keep top-k singular values where k is chosen to fit the error budget, and the matmul becomes two skinny matmuls with k× fewer FLOPs. The trick is that this is only worth it past a crossover point in tile size; small tiles eat the overhead. Per-tile decisioning handles this naturally.

**Product quantization on weight blocks.** Split each weight row into sub-vectors, cluster the sub-vectors across the matrix into a small codebook (say 256 centroids), replace weights with codebook indices. Inference becomes a gather from the codebook plus accumulation. This is the same trick that makes vector search fast in FAISS, and it works on weights because trained weight matrices have heavy-tailed value distributions that cluster well. You can get 8–16× memory compression with <1% quality loss on most LLM layers, and the LUT-based compute is friendly to GPU shared memory.

**Sparse-plus-low-rank decomposition.** Decompose each weight matrix as W ≈ S + UVᵀ, where S is a sparse matrix capturing outliers (the few weights that don't fit the low-rank structure) and UVᵀ is a low-rank base. This is what made LoRA work in reverse — you're discovering, post hoc, that trained models often *are* low-rank plus a sparse correction. SpQR and related quantization schemes are early versions of this idea. The compute pattern is great: low-rank part runs on tensor cores with skinny matmuls, sparse part runs on CUDA cores with predication, both fuse into the same kernel.

**Approximate attention.** Beyond just FlashAttention, you have linear attention variants (Performer, Linformer), sparse attention patterns (sliding window, BigBird-style global+local), and more recently low-rank attention approximations that exploit the empirical observation that attention matrices in trained models are themselves low-rank or sparse for most heads. The framework should be able to detect, per attention head on a calibration set, whether that head needs full softmax attention or whether a cheaper approximation matches its behavior to within tolerance. Different heads in the same layer can use different attention algorithms — there's nothing structural forcing uniformity, that's just an artifact of how libraries are written.

**Speculative decoding done right.** Not exactly weight approximation, but it lives in the same conceptual space: use a cheap approximate model to propose tokens, verify with the expensive exact model, accept what passes. The compiler-level version of this is interesting — you can derive the draft model *from* the target model by aggressive approximation (low-rank + heavy quantization), getting a draft that's structurally aligned with the target and thus has higher acceptance rates than an independently trained small model. EAGLE and Medusa are pointing this direction; a framework that auto-derives draft models from approximation analysis would be a real contribution.

**Weight-stationary outer product approximation for batch-1 decode.** During decode, you're computing y = Wx for a single x. If W has been preprocessed to be low-rank-ish, you compute UVᵀx as U(Vᵀx), which is two skinny matrix-vector products. The Vᵀx step is bandwidth-bound on V (small), and U(...) is bandwidth-bound on U (also small). Total HBM traffic drops by the rank ratio, which directly buys you decode throughput on the bandwidth-bound regime.

## What changes in the achievable performance

The numbers I gave you before assumed exact computation. Let me reframe them with approximation in scope.

For prefill on an H100 running a 70B model, baseline TensorRT-LLM is hitting maybe 40–50% of peak FLOPs. With exact weight specialization plus megakernel fusion, you can push to 70–80% of peak — that was the 2–3× I quoted. With aggressive but quality-preserving approximation layered on, the *useful* throughput goes up another 1.5–2.5× because you're doing meaningfully less arithmetic, not just doing the same arithmetic faster. So 4–6× over current production stacks for prefill is in reach, with sub-1% quality degradation if the per-tile error budgeting is done well.

For batch-1 decode, the story is more dramatic because you're bandwidth-bound. A 4× effective weight compression (from product quantization + low-rank + sparsity, mixed per-tile) gives you roughly 4× decode throughput, modulo overhead. Combined with megakernel fusion eliminating activation round-trips, you're plausibly at 5–8× over a vLLM baseline at batch 1. This is the regime where the wins are largest because the baseline is leaving so much on the table — current decode kernels are spending 80%+ of their cycles on weight loading.

For high-batch decode, you become more compute-bound, and the wins shrink toward the prefill numbers — 2–4×. Still worth doing, but the architecture is doing less heavy lifting because batching already amortized the bandwidth problem.

## The hard problems this surfaces

Three things get qualitatively harder once approximation is in scope.

**Calibration becomes part of the toolchain.** You need a representative calibration set, a quality metric, a sensitivity analysis pass, and a search over per-tile approximation choices that respects a global error budget. This is essentially a constrained optimization problem with millions of variables (one per tile-decision-pair). Doing it well is a research problem; doing it badly produces models that look fine on benchmarks and fail on the long tail. Most current quantization tools are doing it badly.

**Quality is multi-dimensional.** Perplexity is a terrible metric. Task accuracy is better but expensive. Behavior on adversarial inputs, long-context degradation, instruction-following on out-of-distribution prompts — these are all things that aggressive approximation can break in ways that don't show up on standard evals. The honest framework needs to be conservative about what it approximates and provide tools to detect quality regression on dimensions the user cares about. This is half technical, half product.

**The approximation choices are model-dependent in deep ways.** A framework that works great on Llama-style architectures might fall over on Mixture-of-Experts models, on Mamba-style state-space models, on diffusion transformers. Each architecture has different sensitivity patterns and different exploitable structure. The framework either has to be architecture-aware (which limits its scope) or has to discover sensitivity patterns automatically from calibration (which is harder but more general).

## Where this points

The framework that wins here is, I think, fundamentally an AOT compiler with a *learned* component — calibration-driven sensitivity analysis feeds a constrained optimizer that picks per-tile approximation strategies, which then feed a code generator that emits a specialized inference binary. The output is a model that has been compiled *for the deployment*, not just for the architecture. The weights as you knew them have stopped existing — what's left is a custom data structure plus custom code, and the relationship between them is opaque to anyone who didn't run the compilation.

This is also where the moat lives, by the way. cuBLAS can't do this. TensorRT-LLM can do small pieces of it (mostly quantization). vLLM can't do it at all because its abstractions are wrong. A framework that gets this right becomes the standard inference path for any deployment where latency or cost actually matters, which is most of them. The market gap between "what's possible" and "what's shipping" is currently 3–5× on cost per token, and someone is going to close it. The interesting question for you is whether that someone wants to be Neul, or whether you'd rather be the Rust-native lakehouse for the data that feeds it.
