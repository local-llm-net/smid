# Glossary

Terms used throughout the Smid docs. Alphabetical.

## A

**AMX** — Intel Advanced Matrix Extensions. Tile-based instructions on Sapphire Rapids+ (BF16, INT8) and Granite Rapids (adds FP16). The CPU equivalent of GPU tensor cores for matmul. See [targets/cpu-x86-intel.md](targets/cpu-x86-intel.md).

**Algorithm library** — The catalog of implementations registered against IR ops. Each algorithm declares applicability, cost, error, calibration, and codegen. Selection picks one per op. See [05-algorithm-library.md](05-algorithm-library.md).

**Analysis bundle** — The output of the analysis stage. Per-tensor weight-structure data + per-tile sensitivity scores + per-tile error budgets. Content-addressed by `(checkpoint, target, calibration_set)`. See [04-analysis.md](04-analysis.md).

**Annotated graph** — The output of the selection stage: IR with concrete algorithm choices per node, plus the parameters those algorithms need.

**AOT** — Ahead-of-Time (compilation). The opposite of JIT. Smid is AOT.

**Applicability** — A hard constraint on whether an algorithm can be considered for a given op. Examples: "tile must be ≥ 64×64", "weights must be non-negative", "requires SM_90+".

## B

**Backend** — A target-specific code generator. AMX backend, Zen AVX-512 backend, SVE2 backend, Hopper backend, Blackwell backend.

**Backtracking** — In selection, when global validation fails, the optimizer tightens local error budgets on the worst contributors and re-selects. Mandatory.

**Baseline** — An external inference stack we benchmark against. GPU baselines: TensorRT-LLM, vLLM, SGLang. CPU baseline: llama.cpp.

**BLAKE3** — The hash function we use for content addressing. 32-byte output. Fast on CPU.

**Blackwell** — NVIDIA's 2024–2026 GPU architecture. B200 / GB200. New tensor-core MMA shapes; native FP4.

**Bundle** — Short for analysis bundle.

## C

**Calibration set** — Prompts (and optionally references) used during sensitivity analysis to estimate per-tile sensitivity. Critical input. See [11-calibration.md](11-calibration.md).

**CAS** — Content-Addressed Store. Files keyed by their hash. We CAS weights, IR archives, analysis bundles, binaries.

**Codegen** — The compilation sub-stage that emits target-specific code. GPU: `nvcc` on `.cu` files. CPU: Cranelift v0 + clang for hot paths.

**Continuous batching** — vLLM-style request scheduling: batch composition is per-step, not per-request. Throughput multiplier.

**Cranelift** — The Rust-native CPU code generator we use for routine code paths. Fast compile, decent codegen. Falls back to clang for hot kernels. See [adr/0010-cranelift-then-llvm-cpu.md](adr/0010-cranelift-then-llvm-cpu.md).

**cudarc** — The Rust CUDA bindings crate we use for the GPU runtime path. See [adr/0009-cudarc-over-cust.md](adr/0009-cudarc-over-cust.md).

**CUTLASS** — NVIDIA's header-only C++ template library for high-performance GPU GEMMs. We use it as a starting point for our kernel codegen.

## D

**Decode** — Autoregressive token generation (one token per forward pass). Memory-bandwidth-bound at batch ≤ 16. Smid's largest-win regime.

**Dispatcher** — The Rust service that orchestrates CI: pulls jobs from the queue, calls the right `Provider` impl to provision a box, watches webhooks, writes accounting.

## E

**Empirical sensitivity** — The most accurate sensitivity method: inject perturbations per tile, measure output divergence directly. Most expensive.

**Error budget** — The amount of approximation error a given tile's algorithm can introduce. Allocated per-tile by the analysis stage based on sensitivity.

**Error model** — An algorithm's declaration of its worst-case (or distribution-dependent) error vs. the exact computation, given the analyzed weight structure.

## F

**FlashAttention** — The exact attention algorithm of record on Hopper. v3 is the current version.

**FP4** — 4-bit floating point. Native on Blackwell tensor cores (E2M1). Per-tile FP4 vs. FP8 vs. FP16 selection is a Smid-shaped Blackwell capability.

**FP8** — 8-bit floating point (E4M3 / E5M2). Native on Hopper (H100/H200) and Blackwell.

**Fingerprint** — See "Quality fingerprint."

**Fusion** — Merging adjacent ops into one kernel. Megakernel fusion is the limit.

## G

**GH200** — NVIDIA Grace + H100 superchip.

**GB200** — NVIDIA Grace + 2× B200 superchip. Used in the GB200 NVL72 rack-scale system.

**Graviton** — AWS's ARM CPUs. Graviton 3 = Neoverse V1 + SVE 256-bit. Graviton 4 = Neoverse V2 + SVE2 ×4 pipes.

**Greedy with backtracking** — Smid's v1 selection optimizer. Pick cheapest passing local budget; if global fails, tighten worst contributors, repeat.

## H

**Hessian sensitivity** — A more accurate sensitivity method than gradient: diagonal Hessian approximation per tile. Captures second-order effects. 10–100× the cost of gradient.

**Hopper** — NVIDIA's 2022–2024 GPU architecture. H100 / H200. Native FP8.

**HBM** — High Bandwidth Memory. The on-package DRAM stacks on datacenter GPUs.

## I

**IR** — Smid Intermediate Representation. Typed dataflow graph; SSA form; rkyv-archived. See [02-ir.md](02-ir.md).

**Idempotent retry** — Test re-runs that are safe to retry on spot interruption: re-run from the artifact, not from a partial state.

## L

**LoRA** — Low-Rank Adaptation. Additive low-rank deltas to base weights. Three Smid modes: pinned-base, per-LoRA-recompile, LoRA-aware specialization (research). See [10-lora.md](10-lora.md).

**LUT** — Lookup Table. Maddness-style approximate matmul replaces multiply-adds with table lookups against a learned codebook.

## M

**Maddness** — Blalock & Guttag 2021. Approximate matrix multiplication via product-quantization-style hash + table lookup. Major Smid algorithm.

**Megakernel** — A single kernel containing an entire transformer block (or multiple) with weights baked in as constants.

**MLIR** — Multi-Level Intermediate Representation. We deferred MLIR adoption per [adr/0001-mlir-vs-custom-ir.md](adr/0001-mlir-vs-custom-ir.md).

**MMA** — Matrix-Multiply-Accumulate (NVIDIA tensor-core instructions).

**MRDIMM** — Multiplexed Rank DIMM. Doubles per-channel DDR5 bandwidth on Granite Rapids. Up to ~844 GB/s per socket.

## N

**Neoverse** — ARM's server core line. V1 in Graviton 3, V2 in Graviton 4.

**NVLink** — NVIDIA's GPU-to-GPU interconnect. v4 (Hopper, 900 GB/s), v5 (Blackwell, 1.8 TB/s), v5 switched (GB200 NVL72 rack).

**NVRTC** — NVIDIA Runtime Compilation. We don't use it for AOT; reserved for autotuning experiments.

## O

**Op** — An operation in the IR. Matmul, contract, softmax, norm, elementwise, gather, reduce, kv_read, kv_write, sample.

**Onstart** — vast.ai's bootstrap mechanism — a shell script that runs on first container boot. We use the same shape for cloud-init `user_data` on AWS / Latitude. See [development/vastai-workflow.md](development/vastai-workflow.md).

## P

**Per-tile** — Per-block-of-a-weight-tensor. The granularity at which sensitivity is computed and budgets are assigned. Critical to the value prop.

**Pinned-base mode** — LoRA mode 1: compile base with constraints that protect LoRA-touchable layers. LoRA loads at runtime. 1.5–2× speedup.

**Prefill** — The initial forward pass over a prompt's tokens before decode begins. Compute-bound.

**Provider** — The trait that abstracts CI substrates. Impls: `VastAiProvider`, `AwsSpotProvider`, `LatitudeProvider`. See [adr/0011-multi-provider-ci.md](adr/0011-multi-provider-ci.md).

**Product quantization (PQ)** — Approximate weight representation: split weight rows into sub-vectors; cluster sub-vectors into a small codebook; replace weights with codebook indices.

## Q

**Quality fingerprint** — Per-binary embedded calibration set + expected outputs. Runtime can re-validate on demand. See [12-evaluation.md](12-evaluation.md).

## R

**R2** — Cloudflare R2 object storage. $0 egress; we use it for artifact distribution. See [development/object-storage.md](development/object-storage.md).

**rkyv** — The zero-copy serialization framework we use for IR / bundle / binary archives. See [adr/0003-rkyv-for-serialisation.md](adr/0003-rkyv-for-serialisation.md).

**RoPE** — Rotary Positional Embedding. Standard in modern decoder-only LLMs. We precompute sin/cos tables at ingest time.

## S

**Sapphire Rapids** — Intel Xeon 4th gen (8400/8500). First with AMX. See [targets/cpu-x86-intel.md](targets/cpu-x86-intel.md).

**Selection** — The compilation stage that picks one algorithm per op subject to budget constraints. See [06-selection.md](06-selection.md).

**Sensitivity** — How much perturbing a given tile moves output quality. The driver of per-tile error budgets. See [04-analysis.md](04-analysis.md).

**SGLang** — Open-source GPU inference engine. Smid GPU baseline.

**sled** — The embedded KV store we use for the cache index. Behind a `BlobStore` trait. See [adr/0004-sled-with-blobstore-trait.md](adr/0004-sled-with-blobstore-trait.md).

**`.smid`** — The file extension for a compiled Smid binary.

**SMID\\0** — The magic header bytes for Smid rkyv archives.

**Smid IR** — See "IR."

**SVE2** — ARM Scalable Vector Extension v2. Used on Graviton 4 (Neoverse V2) with 4-pipe ×128-bit vectors.

## T

**Target** — A hardware SKU + capability set. Smid is target-parameterized; same compile pipeline, different per-target cost models, algorithm subsets, codegens. See [adr/0006-target-parameterisation.md](adr/0006-target-parameterisation.md).

**Tensor core** — NVIDIA's matrix-multiply-accumulate hardware. Mandatory path for dense fp16/bf16/fp8 work above tile threshold.

**TensorRT-LLM** — NVIDIA's GPU inference engine. Smid GPU baseline.

**Tile** — A fixed-size block of a weight tensor. Per-tile is the granularity for sensitivity and selection.

**Turin** — AMD EPYC 5th gen (9005). Full-width AVX-512 (Zen 5). See [targets/cpu-x86-amd.md](targets/cpu-x86-amd.md).

## V

**vast.ai** — The cheapest reliable source of CUDA spot capacity. Smid's GPU CI substrate. See [development/vastai-workflow.md](development/vastai-workflow.md).

**vLLM** — Open-source GPU inference engine. Smid GPU baseline.

**VNNI** — Vector Neural Network Instructions. AVX-512 INT8 dot-product instructions on AMD Zen 4 / 5.

## Z

**Zen** — AMD's CPU microarchitecture line. Zen 4 in Genoa / Bergamo (double-pumped AVX-512), Zen 5 in Turin (full-width AVX-512).

## See also

- [00-vision.md](00-vision.md).
- [01-architecture.md](01-architecture.md).
