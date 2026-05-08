# ADR 0010 — Cranelift v0, escalate to clang for hot kernels

- Status: Accepted
- Date: planning phase

## Context

CPU codegen has two competing pressures:

- **Compile speed.** Smid is AOT, but compile runs are still measured in hours (analysis stage); we don't want to inflate that further with slow lowering.
- **Codegen quality.** AVX-512 / AMX / SVE2 hot kernels need vectorisation, register allocation, and machine scheduling that's competitive with hand-written intrinsics.

The realistic options:

- **[Cranelift](https://cranelift.dev/)** — Bytecode Alliance, fast compile, decent codegen. Used by Wasmtime in production.
- **[`inkwell`](https://github.com/TheDan64/inkwell) (LLVM)** — slower compile, best codegen quality. Pulls in LLVM.
- **`std::arch` intrinsics** — Rust-native; AVX-512 mostly stable, AMX still nightly.
- **`cc-rs` + clang** — emit `.c` with intrinsics, compile with `clang -O3 -march=native`.

## Decision

**Cranelift v0 for routine code paths; `cc-rs` + clang for AMX / AVX-512 / SVE2 hot kernels.** No `inkwell`/LLVM at compile-time link; we shell out to system `clang` via `cc-rs` instead.

## Consequences

### Positive

- **Fast compile time** for the routine path. Cranelift compiles in seconds, not minutes.
- **All-Rust toolchain** for the routine path. No LLVM build dep on our side.
- **Best-quality codegen for hot kernels** via clang. Clang's autovectorizer + LLVM's machine scheduler frequently match or beat hand-Rust intrinsics for big TMUL / GEMM loops.
- **AMX intrinsic stability** is irrelevant — we use `clang` for AMX exclusively. AMX in Rust's `std::arch` is nightly-only as of early 2026; clang has had stable AMX intrinsics since 2022.
- **Cross-architecture support.** Cranelift backends: x86_64, aarch64, riscv64, s390x. clang covers x86 / AMD x86 / ARM / RISC-V. We get broad reach without re-architecting.

### Negative

- **Two codegen paths in the same compiler.** Cranelift for routine + clang for hot. We accept the complexity; the cost-model picks which path per op.
- **clang must be present at build time** for hot-kernel emission. Our Docker builder image (`nvidia/cuda:12.x-devel`) ships with clang. macOS dev boxes have clang via Xcode CLI tools. CI is fine.
- **Cranelift's optimisation quality lags LLVM.** For routine paths this is OK (the work is small per op). For hot kernels we go to clang; for *medium* hot kernels there's a grey zone. We address per-op via the cost model.

## Per-target specifics

| Target | Routine | Hot kernels |
|---|---|---|
| Sapphire / Emerald (AMX-BF16/INT8) | Cranelift | clang with `-mamx-tile -mamx-bf16 -mamx-int8` |
| Granite (AMX-FP16) | Cranelift | clang with `-mamx-tile -mamx-bf16 -mamx-int8 -mamx-fp16` |
| Genoa / Bergamo (Zen 4, double-pumped AVX-512) | Cranelift | clang with `-march=znver4` |
| Turin (Zen 5, full-width AVX-512) | Cranelift | clang with `-march=znver5` |
| Graviton 3 (SVE) | Cranelift | clang with `-march=armv8.4-a+sve` |
| Graviton 4 (SVE2) | Cranelift | clang with `-march=armv8.6-a+sve2 -mtune=neoverse-v2` |
| Apple M3/M4 (dev only) | Cranelift | Wraps Accelerate `BNNS_*` / `vDSP_*` (no AMX intrinsics) |

## Why not LLVM directly via `inkwell`?

- **Build cost.** `inkwell` brings LLVM's build / link path; that's a heavy dep we'd rather avoid in a Rust-everywhere stack. clang via `cc-rs` shells to the system clang — same LLVM quality without our build pulling LLVM.
- **API verbosity.** `inkwell` is fine, but generating IR programmatically is more code than emitting `.c` source.
- **Future-proofing.** If we want LLVM-quality AOT codegen at compile time, the `cc-rs` + clang path lets us achieve it without committing the whole compiler to `inkwell`.

## Why not just `std::arch` intrinsics?

- **AMX is nightly-only** in Rust; we want to ship on stable.
- **AVX-512 intrinsic ergonomics.** Rust's `std::arch` AVX-512 is functional but more verbose than the C intrinsic equivalents. Clang's `_mm512_*` intrinsics are documented in NVIDIA's / Intel's compiler manuals; lifting code into our `.c` files is more straightforward.
- **portable-simd / `std::simd`** is still nightly with no near-term stabilisation. Not yet usable for our hot kernel paths.

## Build flow for a hot kernel

```
Smid codegen for matmul-fused-with-norm on Granite:
   1. Generate `.c` source with AMX intrinsics.
   2. cc::Build::new()
        .compiler("clang")
        .flag("-O3").flag("-march=native")
        .flag("-mamx-tile").flag("-mamx-bf16").flag("-mamx-fp16")
        .file("matmul-norm.c")
        .compile("matmul-norm");
   3. Link the resulting `.o` into the smid binary.
```

`cc-rs` does the right thing on macOS / Linux / Windows builders.

## Alternatives considered

### `std::arch` only

Verbose; AMX nightly-only. Ruled out.

### `inkwell` only

Heavy build dep. Ruled out per the build-cost argument above.

### clang for everything

Works but slow compile-time per-op. Ruled out for routine path; kept for hot path.

### portable-simd

Not stable. Will revisit when it stabilises and we benchmark it against clang.

## Future revisit criteria

- AMX intrinsics stabilise in Rust → consider lifting hot kernels into Rust intrinsics.
- portable-simd stabilises with competitive output → consider it for the routine path.
- Cranelift's optimisation quality improves to within 10% of LLVM on AVX-512 → consider it for the medium-hot zone.

## See also

- [../07-compilation.md](../07-compilation.md).
- [../targets/cpu-x86-intel.md](../targets/cpu-x86-intel.md).
- [../targets/cpu-x86-amd.md](../targets/cpu-x86-amd.md).
- [../targets/cpu-arm.md](../targets/cpu-arm.md).
