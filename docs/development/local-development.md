# Local Development

How to develop Smid without a GPU (most of the work, especially Lanes A and B), and what to do when you need one.

## Default tooling stack

```toml
# Illustrative — actual versions pinned at Phase 0.
[dependencies]
# Serialisation & storage
rkyv     = { version = "0.8", features = ["bytecheck"] }
sled     = "0.34"           # mandated; behind the BlobStore trait
memmap2  = "0.9"
blake3   = "1"

# Server
axum  = "0.7"
tokio = { version = "1", features = ["full"] }
tower = "0.5"
hyper = "1"

# Observability
tracing             = "0.1"
tracing-subscriber  = { version = "0.3", features = ["env-filter", "json"] }
metrics             = "0.23"
metrics-exporter-prometheus = "0.15"

# ML / weights
safetensors = "0.4"
tokenizers  = "0.20"
hf-hub      = "0.3"

# GPU runtime path
cudarc = { version = "0.13", features = ["cuda-12060", "cublas", "cublaslt", "nvrtc"] }

# CPU codegen path
cranelift-codegen   = "0.110"
cranelift-frontend  = "0.110"
cranelift-module    = "0.110"
cranelift-jit       = "0.110"
cc          = "1"      # for shelling to clang for hot AVX-512/AMX kernels
cpufeatures = "0.2"

# Errors
thiserror = "1"
anyhow    = "1"
```

The `progenitor`-generated vast.ai client lives in `crates/vastai-client/`.

## What runs locally

| Component | Local? | Notes |
|---|---|---|
| Ingestion (checkpoint → IR) | ✅ Yes | Pure CPU; no GPU needed |
| Weight-structure analysis | ✅ Yes | Multi-hour for 70B; trivial for 8B |
| Sensitivity analysis (gradient) | ⚠️ small models | 8B fits on a Mac dev box; 70B needs GPU |
| Sensitivity analysis (Hessian / empirical) | ❌ No | Always remote |
| Selection | ✅ Yes | Pure CPU, fast |
| Compilation (CPU target) | ✅ Yes | Builds run locally and remote |
| Compilation (GPU target — codegen step) | ✅ Yes | Just emits .cu files; no GPU needed for codegen |
| Compilation (GPU target — `nvcc` step) | ⚠️ requires CUDA toolkit | Local on Linux dev box; remote otherwise |
| Compilation (GPU target — testing) | ❌ Remote | vast.ai |
| Runtime testing (CPU target) | ✅ Yes | macOS / Linux |
| Runtime testing (GPU target) | ❌ Remote | vast.ai |

The bulk of compiler development (Lane A frontend, Lane B algorithm library, Lane C scheduling/fusion logic) is CPU-only and runs on a developer laptop. The GPU dependency comes in only for actual kernel testing and runtime verification.

## On a Mac dev box

- macOS arm64 (M-series): everything CPU-only works, including running CPU codegen.
- Run a small model end-to-end on the CPU backend (Apple AMX path via Accelerate) for dev verification.
- Cross-compile to Linux/x86_64 for any artifact destined for vast.ai or AWS — see [cross-compilation.md](cross-compilation.md).

## On a Linux dev box

- Recommended: Ubuntu 22.04 / 24.04, x86_64 or aarch64.
- For any GPU target: install CUDA toolkit 12.6+ matching the production driver version; this lets `nvcc` run locally for codegen testing.
- The full pipeline runs locally up to the kernel-execution step; you only need the GPU instance to actually *run* the compiled kernels.

## Docker builder image

For artifacts destined for remote test instances, build inside Docker so glibc / linker behaviour matches:

```
ghcr.io/neul-labs/smid-builder:cuda-12.6-ubuntu22.04
```

This image has rustup, the CUDA toolkit, `cargo-zigbuild`, `clang`, `cc-rs`-compatible toolchain, and the linker config. `cargo build --target=x86_64-unknown-linux-gnu` inside it produces an artifact that runs on any vast.ai box with driver ≥ what we target.

## `cargo-zigbuild` for the control plane

The non-GPU control-plane binary (the dispatcher) doesn't need CUDA. We build it with [`cargo-zigbuild`](https://github.com/rust-cross/cargo-zigbuild) for clean glibc-version pinning:

```
cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28
```

This pins to glibc 2.28 (Debian 10 / Ubuntu 18.04+ / Amazon Linux 2). Avoids the "your binary works on your laptop but mismatches on the deploy box" class of problems.

## musl + CUDA does not work

CUDA's proprietary libraries assume glibc. We pin glibc 2.28/2.31 for any CUDA-using binary; never musl. The non-GPU control-plane binary can be musl-static if convenient.

## A typical inner loop (Phase 0)

1. Pull or build a checkpoint locally → `smid ingest` → IR + CAS.
2. Run `smid analyze --calibration smid-default-quick` locally — slow on a 70B (use 8B for inner loop), instant on a cached bundle.
3. Run `smid select` locally.
4. Run `smid compile --target h100-sxm-80gb` locally — emits `.cu` files; calls `nvcc` if available; otherwise emits a tarball that the remote box compiles.
5. Hand the resulting binary to the dispatcher (`smid bench --binary ./build/...smid`); it spawns an A100 spot, runs the smoke test, returns results in ~5 min.
6. Iterate on the algorithm library or selection heuristics; repeat from step 2 (most of which is cached).

## What you need to set up before you can do step 5

- A vast.ai API key, exported as `VASTAI_API_KEY`.
- An AWS account with a spot quota and an access key for the CPU lane.
- An R2 bucket (`smid-artifacts`) with R/W creds in `~/.smid/r2-credentials`.
- The dispatcher running locally (or pointing at the dev dispatcher via `SMID_DISPATCHER_URL`).

The first time setup is documented in `docs/development/ci-pipeline.md`.

## Editor / IDE

No requirement, but `rust-analyzer` is well-supported. We use:

- `clippy::pedantic` for lints (project uses `#[deny(...)]` for the strict set).
- `rustfmt` defaults.
- `cargo test` + `nextest` for parallel test runs.
- `cargo nextest run --workspace --no-fail-fast` is the local pre-commit smoke.

## See also

- [cross-compilation.md](cross-compilation.md) — the macOS → Linux story.
- [ci-pipeline.md](ci-pipeline.md) — how the pieces wire together.
