# 07 — Compilation

Compilation is the stage that turns the *annotated graph* (IR + algorithm choices + parameters) into target-specific compiled code plus packed data. Three sub-stages run as a joint pass because their decisions interact: scheduling, fusion, code generation.

## Scheduling

Adapts ideas from [Halide](https://halide-lang.org/) and [Exo](https://exo-lang.dev/): **schedule is separate from algorithm choice**. The algorithm library says *what* to compute; the schedule says *how* and *where*.

### GPU scheduling

For each op (or fused group):

- **Thread / block / warp partitioning.** How many threads cooperate, how work is divided across warps, when warps synchronize.
- **Shared memory layout.** What lives in SMEM, what stays in registers, when to swap.
- **Register pressure.** Per-thread register budget; when to spill to local memory.
- **Occupancy targeting.** Per-SM thread count optimized against memory latency.
- **Tensor core utilization.** Mandatory for dense fp16/bf16/fp8 work above tile threshold.

### CPU scheduling

- **Thread parallelism.** Per-token rather than per-tile (different concurrency model than GPU).
- **NUMA placement.** Per-socket pinning; weights replicated or sharded based on size.
- **AVX-512 / AMX register usage.** Tile-register allocation.
- **Cache-aware tile sizes.** L2-fitting outer tiles, L1-fitting inner tiles.

The same compiler logic drives both; only the lowering pass differs.

## Fusion

Merge adjacent ops where the algorithm choices permit it. **Megakernel fusion is the limit** — entire transformer block as one kernel, weights baked in as constants, activations never touching HBM/RAM during the fused region.

Fusion is profitable only after selection has shrunk per-tile work enough that bandwidth dominates compute. For exact paths (early-phase Smid), fusion compose with weight specialization to capture the "free" wins. For approximate paths (Phase 2+), fusion compose with LUT/lowrank/sparse to capture the "structural" wins.

**Megakernel throughput policy:** Validate batch-one latency and continuous-batch
sizes 2, 4, and 8 independently for every supported model-family topology and
GPU SKU. The request-grid megakernel shares weights while retaining isolated KV
caches, but larger batches may still favor the split cuBLAS path. Promotion is
therefore per batch-size tier: use the one-launch path only where paired timing,
numerical parity, and physical launch telemetry clear the confidence gate.

### Fusion rules

- Element-wise → element-wise: always fusable.
- Matmul → element-wise: fuse the elementwise into the matmul epilogue.
- Norm → matmul: fuse if the matmul's input fits in registers / shared memory.
- Multiple matmuls → multiple matmuls (e.g., QKV): fuse if shared input fits.
- Attention block: fuse softmax inside the attention algorithm; fuse output projection into the residual add.
- Cross-block fusion: only at megakernel boundaries; constrained by register pressure.

The selection stage and the fusion stage interact: an algorithm that requires a particular memory layout may force a fusion choice. We pass selection's output to fusion, fusion proposes a plan, fusion validates that selection's algorithms still satisfy their cost models in the fused context. If they don't, we re-select within the fused subgraph.

## Code generation

### GPU codegen (v0)

- AOT-emit `.cu` files per op (or fused group) using CUTLASS templates as starting points; specialize template parameters from the annotated graph.
- Invoke `nvcc` to compile to cubin; link the cubins into the `.smid` binary.
- Tensor cores for all dense fp16/bf16/fp8 work above tile threshold; CUDA cores for sparse, LUT, predicated work.

We do *not* use NVRTC for AOT. NVRTC is reserved for autotuning experiments where we want runtime kernel parameter sweeps. The default path is offline `nvcc`.

The KV cache lives in HBM with a paged layout (see [08-runtime.md](08-runtime.md)).

Multi-GPU (Phase 5): tensor-parallel via NCCL primitives, communication scheduled by the compiler.

### CPU codegen (v0)

- **Cranelift** for the bulk of CPU codegen. Fast, all-Rust, no LLVM build dep, mature enough.
- **`cc-rs` + clang** for AVX-512 / AMX / SVE2 hot kernels — emit `.c` with intrinsics, compile with `clang -O3 -march=native`, link the resulting `.o` into the binary. LLVM's autovectorizer + machine scheduler frequently match or beat hand-Rust intrinsics for big kernels.
- Per-target intrinsic feature gates via `cpufeatures` (RustCrypto's CPU feature detection crate).

The KV cache lives in RAM; bandwidth limits decode hard, which is why CPU-favoured algorithms like Maddness LUT matmul are valuable.

Multi-socket (Phase 5): tensor-parallel via shared memory rather than NCCL.

### Why `nvcc` + Cranelift instead of MLIR

MLIR via [`melior`](https://github.com/raviqqe/melior) is architecturally "right" — real industrial IR, dialect ecosystem (linalg, gpu, nvvm), conversion patterns, the LLVM dialect for codegen. We considered it. We are deferring it.

Two reasons: (1) MLIR is a heavy build dep that locks us to LLVM build infrastructure and ABI churn each MLIR release; (2) our IR is small and bounded, and the bulk of our value-add is at the algorithm-substitution layer, not at the IR-rewrite layer where MLIR shines.

We can adopt MLIR for specific lowerings later — e.g., a future `gpu`/`nvvm`-dialect path for Blackwell — without committing the whole compiler to it. See [adr/0001-mlir-vs-custom-ir.md](adr/0001-mlir-vs-custom-ir.md).

## Target parameterization

The compiler is *target-parameterized*: same scheduling and fusion logic, different lowering passes. Estimate ~70% of compiler code is shared, ~30% is per-target. The `Target` type carries:

```rust
struct Target {
    arch: Arch,                 // Cuda { sm: 90 }, X86 { amx: true, avx512: Full }, Arm { sve2: true }, ...
    memory: MemoryHierarchy,    // HBM / DDR sizes and BW; cache levels
    interconnect: Option<Interconnect>,  // NVLink, Infinity Fabric, UPI, none
    capabilities: TargetCapabilities,    // FP8? FP4? AMX-FP16? SVE2 width?
}
```

Adding a new target SKU is a `Target` config addition, not a rewrite. New architectures (like Blackwell tensor cores) are larger — typically a quarter of work for a new MMA-shape backend.

## What the user sees

The target capability context is derived from the requested CUDA SM. Algorithm
selection is an executable contract: a planning-only candidate cannot be
reported as selected unless the artifact format, emitter, and runtime all carry
its lowering. In the default exact path, weight-structure scans are skipped
because they cannot change code generation; they run only while explicitly
evaluating experimental approximation candidates.

```
$ smid compile \
    --selection ./selection/3a4f...c2-h100.selection \
    --target    h100-sxm-80gb \
    --out       ./build/

[1/4] Scheduling: 11,328 ops, 96 fused groups proposed
[2/4] Fusion validation: ok
       1 backtrack on layer 17 (LUT codebook didn't fit register budget at proposed tile size)
[3/4] GPU codegen: 96 .cu files emitted, nvcc -O3 -arch=sm_90a in parallel
       96/96 compiled in 4m 12s on 16 vCPU
[4/4] Linked into ./build/llama-3-8b-h100.smid (3.8 GB; weights packed: 3.5 GB)
       Estimated peak HBM working set: 12 GB
       Estimated decode throughput: 14,200 tok/s (batch 64, seq 1024)
```

## Out of v1 scope

- **MLIR adoption.** Deferred per ADR; revisit if Blackwell or a future GPU forces it.
- **Multi-GPU codegen.** Phase 5.
- **Hybrid CPU+GPU codegen.** Phase 5; e.g., embedding lookup + sampling on CPU, transformer body on GPU.
- **AMD GPU codegen** (HIP / Composable Kernels). v1.1+.
- **Runtime autotuning** via NVRTC. Phase 6+.
