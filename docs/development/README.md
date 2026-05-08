# Development

This directory documents the day-to-day workflow of building Smid: how the code gets built, where it gets tested, how artifacts flow, what costs what, and how to run locally without a GPU.

| Doc | Topic |
|---|---|
| [local-development.md](local-development.md) | No-GPU dev path; CPU dev mode; what runs where. |
| [vastai-workflow.md](vastai-workflow.md) | GPU dev/test on vast.ai: API, `onstart.sh`, bidding, hot pools. |
| [cpu-dev.md](cpu-dev.md) | CPU dev/test: hourly cloud only; AWS spot + Latitude.sh. |
| [object-storage.md](object-storage.md) | Cloudflare R2 bucket layout, presigned URLs, content-addressed protocol. |
| [ci-pipeline.md](ci-pipeline.md) | The unified dispatcher; `Provider` trait; build → spawn → run → teardown. |
| [cost-model.md](cost-model.md) | `$/successful-test` for GPU; variable-only for CPU; saturation invariants. |
| [cross-compilation.md](cross-compilation.md) | macOS dev → Linux/x86_64 + CUDA. |

## Two principles

### 1. Idle hardware is a control-plane bug

Rented GPU instances are either running, fetching the next job (≤60 s), or torn down. Idle > 60 s on a rented GPU is a routing bug, not a fact of life. The dispatcher panics in dev and alarms in prod. See [cost-model.md](cost-model.md).

### 2. CPU is hourly, no standing infrastructure

For Phase 0/1/2, CPU testing is **on-demand cloud spawn from a developer's laptop or a single CI runner**. No always-hot Hetzner Robot dedicated. No CPU dispatcher. The break-even for always-hot bare metal is ~150 test-hours/SKU/month at ≥80% saturation; we won't approach that pre-v0.4. Re-evaluate at the v0.4 → v0.5 boundary.

## The architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│ Local dev box / GitHub Actions runner                                     │
│   1. cargo build inside nvidia/cuda:12.x-devel-ubuntu22.04 Docker image   │
│   2. zstd -19 the artifact; blake3 it                                     │
│   3. Upload to R2 keyed by ${git_sha}/${target}/runner.tar.zst            │
│   4. Enqueue test job in the dispatcher (sled-backed queue)               │
└──────────────────────────────────────────────────────────────────────────┘
                                    ↓ ↑
┌──────────────────────────────────────────────────────────────────────────┐
│ Dispatcher (small Rust service, lives on a $5/mo VM)                      │
│   - Provider trait with multiple impls:                                   │
│       VastAiProvider     (GPU spot)                                       │
│       AwsSpotProvider    (CPU spot — primary CPU lane)                    │
│       LatitudeProvider   (CPU bare metal — bare-metal-when-needed)        │
│   - Picks cheapest provider satisfying the job's SKU constraint           │
│   - Tracks per-instance idle time; tears down on idle-timeout             │
│   - Emits cost telemetry ($/successful-test, weekly $-spend rollup)       │
└──────────────────────────────────────────────────────────────────────────┘
                                    ↓ ↑
┌──────────────────────────────────────────────────────────────────────────┐
│ Rented instance (per-SKU)                                                 │
│   - Boots from slim image                                                 │
│   - onstart.sh: pulls artifact from R2 via presigned URL                  │
│   - Polls dispatcher for job; runs; uploads result; POSTs status; shuts   │
└──────────────────────────────────────────────────────────────────────────┘
```

Every component is documented in this directory. Read [ci-pipeline.md](ci-pipeline.md) for the full unified picture; the per-substrate docs go deeper on each.

## What this directory does NOT cover

- The application layer (compiler logic, algorithm library) — that's [../05-algorithm-library.md](../05-algorithm-library.md), [../07-compilation.md](../07-compilation.md), etc.
- Per-target codegen specifics — see [../targets/](../targets/).
- The runtime server — see [../08-runtime.md](../08-runtime.md).
- Quality eval methodology — see [../12-evaluation.md](../12-evaluation.md).
- Performance benchmarking — see [../13-benchmarks.md](../13-benchmarks.md).
