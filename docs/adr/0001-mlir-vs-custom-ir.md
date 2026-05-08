# ADR 0001 — MLIR via melior vs. custom typed-graph IR

- Status: Accepted
- Date: planning phase, ratified at Phase 0 kickoff

## Context

Smid needs an intermediate representation that the algorithm library and code generator share. There are two realistic paths:

1. **MLIR via [`melior`](https://github.com/raviqqe/melior)** — Rust bindings to MLIR. Reuses `linalg`, `gpu`, `nvvm`, `vector` dialects; conversion patterns; bufferization; the LLVM dialect for codegen.
2. **Custom typed-graph IR**, owned by Smid, rkyv-archived, with a small bounded op set (matmul, contract, softmax, norm, elementwise, gather, reduce, kv_read, kv_write, sample).

Both options have shipped before. XLA / IREE / TVM all sit somewhere on the spectrum: they have custom IR layers above, descend into LLVM/MLIR for the final lower.

## Decision

**Custom typed-graph IR.** Cranelift for the CPU codegen v0; `nvcc` invoked on Smid-generated `.cu` files (CUTLASS templates as starting points) for GPU. We do *not* adopt MLIR/melior in v1. MLIR remains a candidate for specific lowerings later — e.g., a future `gpu`/`nvvm`-dialect path for Blackwell — without committing the whole compiler to it.

## Consequences

### Positive

- **Lighter build.** No MLIR / LLVM build-time dependency for the compiler. Faster iteration; CI stays cheap.
- **Stable on-disk format.** Our IR is rkyv-archived with a magic header + version. Forward-compat across rkyv major versions is in our hands. MLIR's bytecode format has shifted across LLVM major releases; we'd inherit that churn.
- **Bounded op set.** ~10 ops cover all of decoder-only-LLM v1 scope. The IR is small enough to reason about completely; algorithm-library trait dispatch is exhaustive.
- **No verbose Rust API.** MLIR is verbose because MLIR itself is verbose; the Rust bindings necessarily inherit that. Our IR's Rust types are direct enums with `derive`.
- **No C++ exception / RTTI surface.** melior wraps MLIR's C API but underneath it's C++; ABI churn each LLVM major release is a real cost.

### Negative

- **No `linalg` ecosystem.** We have to hand-implement loop nest construction, vectorisation hints, and tile-shape autotuning. (We do this anyway for the "algorithm-substitution under per-tile error budgets" thesis — there's not much in MLIR's `linalg` that maps to "pick a Maddness LUT vs. a Performer kernel.")
- **No conversion pattern infrastructure.** When we want a transformation pass, we write it ourselves rather than declaring it in DRR / Tablegen. We accept this; the passes we need are few and tightly scoped.
- **No automatic gpu/nvvm path.** We emit `.cu` source and call `nvcc`. This is slower in compile-time-per-kernel than going directly to NVPTX, but `nvcc` is well-tuned for the CUTLASS-template-instantiation patterns we're producing.
- **No reuse of MLIR's bufferization.** We do our own memory-planning pass. Scope is small; tractable.

### Neutral

- We can revisit. The `Algorithm` trait's `codegen` method is opaque from the IR's perspective — what's emitted is a target-specific blob (cubin, `.o`, etc.). If a future lowering wants to lower-via-MLIR for B300 or some new hardware, it can do so without rewriting the rest of the compiler.

## Alternatives considered

### MLIR via melior — rejected

Architecturally "right" but locks the project to LLVM build infrastructure and ABI churn. A heavy build dep when our value-add is at the algorithm-substitution layer, not at the IR-rewrite layer where MLIR shines.

### inkwell (LLVM bindings) — rejected for the IR layer

Lower-level than MLIR — at the SSA-IR level, not high-level tensor IR. Useful for the *last mile* of CPU codegen if we escalate from Cranelift, but not a complete IR-layer answer.

### Cranelift's CLIF as the high-level IR — rejected

Cranelift is designed for *fast* compilation, not maximal optimization, and CLIF doesn't model tensor ops. We use Cranelift for the last mile of CPU codegen (Phase 0 baseline), but it's not a tensor IR.

### TVM Relay / Relax IR — rejected

Mature, ML-focused, but Python-centric and the Rust bindings are weak. Adopting Relay would mean adopting TVM's compile pipeline, which competes with what we're trying to build.

## Future revisit criteria

We re-evaluate adopting MLIR for specific lowerings if any of these happen:

- A future GPU architecture has primitives that map cleanly to existing MLIR dialects (e.g., NVIDIA's `nvvm` dialect already covers Blackwell; if we start emitting Blackwell-specific MMA shapes from scratch, the work might exceed the cost of pulling in melior).
- Customer pull for AMD MI300X support that benefits from MLIR's `gpu` dialect (the `gpu`-to-ROCDL path is real).
- Compile time per kernel becomes a bottleneck and we want a faster path than `nvcc`.

## See also

- [../07-compilation.md](../07-compilation.md).
- [../02-ir.md](../02-ir.md).
