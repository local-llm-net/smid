# Development

This directory documents the day-to-day workflow of building Smid: how the code gets built, where it gets tested, how artifacts flow, what costs what, and how to run locally without a GPU.

| Doc | Topic |
|---|---|
| **[autonomous-loop.md](autonomous-loop.md)** | **Agent playbook: verify → diagnose → fix → re-verify. Test layer cake (L0–L4), component tags, CLI commands, bright lines. Read this first.** |
| [dev-loop-automation.md](dev-loop-automation.md) | The Claude-driven operating model: lead + fan-out subagents, the decide-vs-ask matrix, semi-autonomous batches, resumability. Read after autonomous-loop.md when driving more than one fix. |
| [progress-analysis.md](progress-analysis.md) | Research ↔ reality map: thesis vs. what's proven on silicon, the L0–L4 ladder, the throughput-path findings, the cost ledger. The honest state-of-the-project snapshot. |
| [gpu-learning-batches.md](gpu-learning-batches.md) | Confidence-batched H100/L4 learning plan: discriminating cases, paired A/B runs, promotion rules, and artifact cadence. |
| [failure-catalog.md](failure-catalog.md) | Every non-trivial GPU dev-loop failure as a standalone case study (symptom → false leads → root cause → fix → lesson). Five reusable clusters. |
| [vastai-workflow.md](vastai-workflow.md) | GPU dev/test on vast.ai: orchestrator flow, `/persistent` vs `/scratch`, heartbeats, cost ceilings. |
| [object-storage.md](object-storage.md) | Hetzner Object Storage key layout, schemas for telemetry/dedup/heartbeats/failure capture. |
| [local-development.md](local-development.md) | No-GPU dev path; CPU dev mode; what runs where. |
| [cpu-dev.md](cpu-dev.md) | CPU dev/test: hourly cloud only; AWS spot + Latitude.sh. |
| [ci-pipeline.md](ci-pipeline.md) | The unified dispatcher (older scaffolding; new work lands in `smid-orchestrate`). |
| [cost-model.md](cost-model.md) | `$/successful-test` for GPU; variable-only for CPU; saturation invariants. |
| [cross-compilation.md](cross-compilation.md) | macOS dev → Linux/x86_64 + CUDA. |
| [test-plan.md](test-plan.md) | Pre-loop test design; superseded for active iteration by autonomous-loop.md. |

## Three principles

### 1. Idle hardware is a control-plane bug

Rented GPU instances are either running, fetching the next job, or torn down. The orchestrator's idle watchdog enforces this (default 5 min); see [cost-model.md](cost-model.md).

### 2. CPU is hourly, no standing infrastructure

For Phase 0/1/2, CPU testing is **on-demand cloud spawn from a developer's laptop or a single CI runner**. No always-hot Hetzner Robot dedicated. No CPU dispatcher.

### 3. Cost ceilings are enforced in code, not docs

Per-job ($1) and per-session ($20) ceilings live in `SpendTracker::check`. The orchestrator refuses to provision when the `Provider` trait isn't wired — so an accidental `smid orchestrate` while iterating cannot spend money. The vast.ai `Provider` impl, when added, must respect both ceilings. See [autonomous-loop.md §5](autonomous-loop.md#5-bright-lines-do-not-cross).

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
