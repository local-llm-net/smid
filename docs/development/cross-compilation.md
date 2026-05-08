# Cross-Compilation

Most Smid developers work on a Mac. Most production targets are Linux/x86_64 with CUDA. This doc covers the bridge.

## Three target archetypes

| Target | Build path | Notes |
|---|---|---|
| **CPU dispatcher / non-GPU control plane** | `cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28` from macOS | Static-ish glibc 2.28 pin. Pure Rust; no system deps. |
| **GPU server (links CUDA)** | Docker `nvidia/cuda:12.x-devel-ubuntu22.04` builder, `cargo build` inside | CUDA toolkit only ships on Linux; we always build inside the official NVIDIA Ubuntu image. |
| **CPU production server** | `cargo zigbuild` or Docker | Same as dispatcher; nothing Linux-only beyond glibc. |

## `cargo-zigbuild`

[`cargo-zigbuild`](https://github.com/rust-cross/cargo-zigbuild) wraps `cargo` with `zig cc` as the linker. Handles glibc version pinning cleanly:

```
$ cargo install --locked cargo-zigbuild
$ rustup target add x86_64-unknown-linux-gnu

$ cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28
```

This produces a binary that runs on any Linux x86_64 with glibc ≥ 2.28 (Debian 10, Ubuntu 18.04+, Amazon Linux 2). No "your laptop has glibc 2.40 and your prod box has 2.31" surprises.

## Docker builder

For CUDA-linked binaries, build inside Docker:

```
$ docker buildx build \
    -f Dockerfile.builder \
    --platform linux/amd64 \
    --target builder \
    -t smid-builder:cuda-12.6 \
    .
$ docker run --rm \
    --platform linux/amd64 \
    -v "$PWD":/workspace \
    smid-builder:cuda-12.6 \
    bash -c 'cd /workspace && cargo build --release --target x86_64-unknown-linux-gnu'
```

`Dockerfile.builder`:

```dockerfile
FROM nvidia/cuda:12.6.0-devel-ubuntu22.04 AS builder

RUN apt-get update && apt-get install -y \
        build-essential clang lld pkg-config libssl-dev curl git \
    && rm -rf /var/lib/apt/lists/*

ENV PATH=/root/.cargo/bin:$PATH \
    RUSTUP_HOME=/root/.rustup \
    CARGO_HOME=/root/.cargo

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain 1.84.0
RUN cargo install --locked cargo-chef cargo-nextest

WORKDIR /workspace
```

Multi-stage with `cargo-chef` for dependency caching cuts incremental build to ~2 min on cache hit.

## musl + CUDA does not work

CUDA's proprietary libraries (`libcuda.so`, `libcudart.so`, `libcublas.so`, ...) assume glibc. **Don't try to build a CUDA-linked Smid binary against musl** — it will link but segfault on first dlopen.

For the non-GPU control-plane binary (the dispatcher, CLI tools), musl-static is fine and produces a single-file binary.

## Cross-compiling from Apple Silicon

`cargo-zigbuild` works directly on M-series Macs:

```
$ cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28
```

For ARM64 Linux (Graviton testing artifacts):

```
$ cargo zigbuild --release --target aarch64-unknown-linux-gnu.2.28
```

For CUDA-linked builds, run the Docker flow inside qemu-emulated x86 containers. It works but is 3–5× slower than native build:

```
$ docker run --rm --platform linux/amd64 -v "$PWD":/workspace ...
```

In practice, for CUDA builds we point CI at a Linux x86_64 GitHub Actions runner; we don't try to run that loop on a Mac except for emergencies.

## Linker / dependency surprises

- **Don't link `libstdc++` if you can help it.** Pure Rust, plus one bottle of system C deps via `cc-rs`, plus CUDA via `cudarc` (which dlopens at runtime). Avoid C++.
- **`cudarc` does not need CUDA at link time** — it dlopens. So a binary built without CUDA on the link path can still be CUDA-aware at runtime, as long as the runtime system has the right `libcuda.so`.
- **`safetensors` and `tokenizers` are pure Rust.** No fuss.
- **`sled` and `rkyv` are pure Rust.** No fuss.

## CI matrix

GitHub Actions runs:

- macOS arm64: `cargo nextest run --workspace` smoke (CPU-only tests).
- Ubuntu 24.04 x86_64: same, plus `cargo zigbuild` for the dispatcher artifact, plus the Docker build for the GPU artifact.
- Ubuntu 24.04 arm64 (when GHA arm runners are stable): smoke for the Graviton path.

Per-PR fan-out cap is enforced before any remote-instance spend; CI never exceeds the budget envelope.

## See also

- [local-development.md](local-development.md) — getting set up.
- [ci-pipeline.md](ci-pipeline.md) — what happens after the build.
