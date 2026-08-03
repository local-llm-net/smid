# Smid

Smid is a research-stage, ahead-of-time inference compiler written in Rust.
It specializes a frozen model checkpoint for fixed shapes, weights, and target
hardware, then packages the result as a self-contained `.smid` artifact served
through an OpenAI-compatible API.

> **Status (July 2026): active prototype.** The 17-crate pipeline is implemented
> and the workspace test suite is green. The exact-execution path has passed
> live GPU validation through L3 (serve + probe). The matched-quality L4
> benchmark is still open, so Smid does **not** yet claim a measured production
> speedup. Approximate algorithms remain gated until empirical validation.

## Why Smid

General-purpose inference engines must support changing models, shapes, and
hardware. A deployed model fixes all three. Smid explores how much of that
generality tax can be removed when compilation may:

- analyze weight structure and sensitivity offline;
- choose implementations per operation and tile under explicit error budgets;
- fuse transformer regions and specialize kernels for one hardware SKU;
- emit a content-addressed, mmap-loaded deployment artifact; and
- continuously compare throughput, latency, quality, and cost against pinned
  baselines on the same hardware.

The long-term hypothesis is a 3–5× cost-per-token improvement. It is a research
target, not a current benchmark result. Performance claims only ship with a
pinned baseline, exact SKU, workload, quality threshold, and raw run artifact.

## What works today

| Area | Current state |
|---|---|
| Ingestion and IR | Safetensors ingestion, normalized IR, rkyv archives, content-addressed caching; GGUF is detected but not yet ingested |
| Analysis and selection | Weight-structure analysis, exact algorithm selection, explicit opt-in for unvalidated approximations |
| CUDA path | Weight-specialized code generation, fused regions, BF16/FP16 WMMA execution |
| Runtime | Scheduler, paged KV cache, streaming chat completions, `/health`, `/v1/models`, and OpenAI-compatible serving |
| Validation | L0 smoke, L1 kernel checks, L2 graph fingerprints, and L3 serve + probe validated on rented GPUs |
| Benchmarking | vLLM/SGLang process baselines, strict workload/SKU selection, concurrent batch measurement, TTFT and token throughput |
| Operations | Cost-capped vast.ai campaigns, object-store artifacts, heartbeats, failure captures, offline replay, and spend telemetry |

The main gap is L4: a clean, matched-quality Qwen2.5-7B measurement against
pinned vLLM and SGLang baselines. See the
[research-to-reality map](docs/development/progress-analysis.md) for the
detailed, intentionally candid assessment.

## Quick start

Smid requires Rust 1.79 or newer. A CUDA toolkit is optional for the local CPU
smoke path.

```bash
git clone https://github.com/neul-labs/smid.git
cd smid
cargo build -p smid-cli
cargo test --workspace
cargo run -p smid-cli -- component-tests smoke
```

Inspect the complete CLI:

```bash
cargo run -p smid-cli -- --help
```

The compiler/runtime flow is:

```bash
smid ingest \
  --checkpoint ./model \
  --out ./cache

smid analyze \
  --ir ./cache/module.smid-ir \
  --checkpoint ./model \
  --target h100-sxm-80gb

smid select \
  --bundle ./cache/module.smid-analysis \
  --target h100-sxm-80gb

smid compile \
  --checkpoint ./model \
  --target h100-sxm-80gb \
  --out ./build \
  --name my-model

smid serve \
  --binary ./build/model.smid \
  --addr 127.0.0.1:3000
```

For a release family matrix, repeat `--model MODEL_ID=CHECKPOINT` with
`smid compile-matrix --target ... --out ... --jobs 2`; it bounds compiler
processes, reuses only publication-valid archives, collects cell failures, and
prints the exact campaign artifact map.

Unvalidated approximate algorithms are disabled by default. Enabling them
requires the explicit `smid compile --experimental-approx` flag. Compilation
also requires every selected algorithm to have an executable lowering;
planning-only candidates such as the current cuBLASLt model are never silently
reported as active while a different kernel is emitted.

## Architecture

```text
checkpoint
    │
    ▼
ingestion ──► normalized IR ──► analysis bundle
                                      │
                                      ▼
                              algorithm selection
                                      │
                                      ▼
                         schedule + fusion + codegen
                                      │
                                      ▼
                               .smid artifact
                                      │
                                      ▼
                          thin serving runtime / API
```

Stages before serving run offline and may use a large compile budget.
Deployment loads a versioned archive containing model metadata, tokenizer
assets, IR, weights, schedules, and generated code.

## Benchmark discipline

`smid bench` rejects unknown baselines, workloads, and target protocols rather
than silently falling back to defaults. A benchmark records aggregate generated
tokens over wall time and request-level time to first token; failed or partial
batches fail the run.

Supported workload names are:

- `chat-mixed`
- `long-context-decode`
- `long-prefill`
- `throughput-batch-8`

Supported reproducibility targets are `h100-sxm-80gb`, `h200-sxm-141gb`,
`a100-sxm-80gb`, `a100-sxm-40gb`, and `any-cuda-spot`.

GPU campaigns have a separate spend confirmation guard. Dry-run expansion does
not provision hardware:

```bash
smid orchestrate --campaign campaigns/l4-bench-diag.yaml --dry-run
```

See the [autonomous loop](docs/development/autonomous-loop.md) for the L0–L4
validation ladder and its operational safety rules.

## Repository guide

1. [Vision and falsifiable thesis](docs/00-vision.md)
2. [Architecture](docs/01-architecture.md)
3. [Roadmap](docs/roadmap/README.md)
4. [Local development](docs/development/local-development.md)
5. [Current progress](progress/CURRENT.md)
6. [Failure catalog](docs/development/failure-catalog.md)

The crate ownership map and current CLI reference live in
[docs/development/autonomous-loop.md](docs/development/autonomous-loop.md).

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) and run
`cargo test --workspace` before submitting changes. Changes that affect public
engine APIs, IR compatibility, selection semantics, or paid-provider behavior
need explicit review.

## License

The final license has not been selected. Until it is, all rights are reserved;
see [LICENSE](LICENSE).
