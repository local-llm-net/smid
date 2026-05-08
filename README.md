# Smid

> **Status:** pre-alpha. No code yet — this repository is the design and roadmap for what we're about to build. The first commit lives in [docs/roadmap/phase-0-foundation.md](docs/roadmap/phase-0-foundation.md).

**Smid** is a Rust ahead-of-time inference compiler. You hand it a frozen model checkpoint and a target hardware SKU; it hands you back a single self-contained binary in which the model has been compiled, structurally analyzed, approximated where calibration permits, fused, and code-generated for *that specific deployment*.

The thesis: production stacks (TensorRT-LLM, vLLM, SGLang, llama.cpp) leave **3–5× cost-per-token on the table** because they treat each operation as parametric over arbitrary inputs and each weight tensor as opaque. For a deployed model, neither is true. Shapes are fixed, weights are fixed, hardware is fixed, compile budget is unlimited. Specializing on all of that — and substituting approximate algorithms wherever a calibration set says it's safe — closes the gap.

## What you get

- **Per-tile algorithmic substitution.** Each operation has multiple implementations registered against it. The compiler picks the cheapest one whose output matches the exact version within a calibrated per-op error budget. Maddness LUT matmul, sparse + low-rank decompositions, Performer-style linear attention, polynomial softmax, approximate top-k sampling — selected per-tile, not globally.
- **Megakernel fusion.** Entire transformer blocks compiled to single kernels with weights baked in as constants. Activations never touch HBM/RAM during the fused region.
- **Target-parameterized.** Same analysis pipeline, separate algorithm libraries and code generators per target. NVIDIA H100/H200/A100/L40S/B200 and modern x86 (AMX on Intel Sapphire/Emerald/Granite, AVX-512 on AMD Genoa/Bergamo/Turin) and ARM (Graviton 3/4) are all in scope from v0.4. AMD MI300X and GB200 NVL72 are post-GA.
- **Zero-copy on-disk.** IR, analysis bundles, and the final `.smid` binary are content-addressed [rkyv](https://rkyv.org/) archives, mmap-loaded at runtime. Recompiles cache aggressively against checkpoint hashes.
- **Continuous baselines.** Every Smid build reports throughput / latency / quality / `$/M-token` against pinned versions of TensorRT-LLM, vLLM, SGLang, and llama.cpp on the same hardware. Speedup claims that don't cite the baseline tag, the SKU, the workload, and the matched-quality threshold do not ship.

## How it fits together

```
[ Frozen Model Checkpoint ]
         ↓
[ 1. Ingestion ]         parse checkpoint, extract graph, normalize ops
         ↓
[ 2. Analysis ]          weight structure + per-tile sensitivity
         ↓
[ 3. Selection ]         per-op algorithm choice under error budget
         ↓
[ 4. Compilation ]       schedule, fuse, codegen
         ↓
[ 5. Packaging ]         link runtime, produce binary
         ↓
[ Smid Binary ]
         ↓
[ Runtime ]              load, serve OpenAI-compatible API, observe
```

Stages 1–4 run offline (target-aware, calibration-set-driven, hours of compile budget). Stage 5 produces the deployable artifact. The runtime is intentionally thin — all meaningful decisions happen at compile time.

## Reading order

1. [docs/00-vision.md](docs/00-vision.md) — the thesis, the wins, what we're not doing.
2. [docs/01-architecture.md](docs/01-architecture.md) — the 5-stage pipeline in one page.
3. [docs/roadmap/README.md](docs/roadmap/README.md) — phases × swimlanes; what gets built when.
4. Pick the lane that interests you:
   - **Frontend & IR:** [docs/02-ir.md](docs/02-ir.md), [docs/03-ingestion.md](docs/03-ingestion.md)
   - **Algorithms & Analysis:** [docs/04-analysis.md](docs/04-analysis.md), [docs/05-algorithm-library.md](docs/05-algorithm-library.md), [docs/06-selection.md](docs/06-selection.md)
   - **Codegen & Backends:** [docs/07-compilation.md](docs/07-compilation.md), [docs/targets/README.md](docs/targets/README.md)
   - **Runtime, Infra & Tooling:** [docs/08-runtime.md](docs/08-runtime.md), [docs/development/README.md](docs/development/README.md)

The hardware target list and commercial ranking is in [docs/targets/hardware-matrix.md](docs/targets/hardware-matrix.md).

## Tooling

Rust, end to end. [`rkyv`](https://rkyv.org/) for zero-copy IR / bundle / binary serialization. [`sled`](https://github.com/spacejam/sled) (behind a `BlobStore` trait so we can swap to `redb` if it stays stale) for the analysis cache. [`cudarc`](https://github.com/coreylowman/cudarc) for the GPU runtime path; `nvcc` + CUTLASS templates for AOT-emitted kernels. [Cranelift](https://cranelift.dev/) for CPU codegen v0, with a planned escalation to `clang -O3 -march=native` via emitted `.c` for AVX-512 / AMX hot kernels. [`axum`](https://github.com/tokio-rs/axum) + [`tokio`](https://tokio.rs/) for the OpenAI-compatible serving layer.

CI uses [vast.ai](https://vast.ai) for GPU testing (cheapest CUDA spot) and AWS spot + Latitude.sh for CPU on-demand. Artifacts flow through [Cloudflare R2](https://developers.cloudflare.com/r2/) ($0 egress is decisive at our scale). The lead metric is `$/successful-test`. The hard invariant is that rented hardware is never idle — see [docs/development/cost-model.md](docs/development/cost-model.md).

## License

TBD. Smid is a moat; the license model is a strategic decision being deferred until we know what we have. See [LICENSE](LICENSE) for the placeholder and [docs/adr/](docs/adr/) for related discussion.

## Contributing

There's nothing to contribute *to* yet. If you want to follow along: read [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/development/README.md](docs/development/README.md). When code starts landing in Phase 0, the lane structure in [docs/roadmap/README.md](docs/roadmap/README.md) is how you find an entry point.
