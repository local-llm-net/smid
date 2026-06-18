# Working on smid as an agent

This file is read automatically by Claude Code at the start of every session in this repo. Treat it as the briefing.

## What smid is

An AOT inference compiler for transformer LLMs. Reads a checkpoint, produces a `.smid` binary that runs faster than vLLM / TRT-LLM / SGLang at exact-equivalent quality, by combining weight specialisation, megakernel fusion, tile-shape autotuning, and (later) approximation.

## Current phase

**Phase 1 — Exact Specialization (v0.2), ~92% complete as of 2026-06-10.**
Workspace: **282 tests passing.** Runtime drives multi-node CPU inference; GPU launch path is wired via cudarc and the harness can now drive real L0/L1 component-tests on a vast.ai box. The autonomous dev-loop infrastructure (campaign orchestrator, L0–L2 verifiers, replay, triage) is **live** end-to-end against vast.ai + Backblaze B2.

Object store: **Backblaze B2** (bucket `smid-test`, region `us-west-000`) is the live default. Hetzner still works via `from_hetzner_env()`. `smid storage ping` / `presign` / `upload-binary` / `vastai-orphans` all validated against the live bucket.

vast.ai harness: `cmd_orchestrate` provisions through a generic `VastAiProvider`. Cross-compile pipeline (`Dockerfile.build` + `scripts/build-linux-docker.sh`) produces a Linux smid binary on macOS via OrbStack/Docker; `smid storage upload-binary` publishes it content-addressed; the campaign YAML's `smid_binary_key` references it; the onstart curls a presigned URL, runs `smid component-tests <layer>`, and the host runner pulls failure capture on FAIL / timeout.

Layer support today: **L0** (`smid component-tests smoke`, CPU-only, `python:3.11-slim` image) and **L1** (`smid component-tests kernels --upload-on-failure`, CUDA-capable spot via `any-cuda-spot` SKU + `nvidia/cuda:12.6.0-devel-ubuntu22.04`). L2 fingerprint, L3/L4 bench against vLLM/SGLang/TRT-LLM remain.

Spend guard rails: `--confirm-spend` is required for live provisioning; `--dry-run` parses + prints the matrix and exits. `SpendTracker` enforces per-job + per-session caps; provider's `provision` has try/destroy-on-error; `terminate_instance` double-DELETEs failed-boot stopped contracts; `smid storage vastai-orphans [--destroy]` is the label-gated leak-detector.

## Progress

Live dev-loop + GPU-run log: see `progress/CURRENT.md` (regenerable; chronological entries in `progress/runs/` and `progress/iterations/`). The orchestrator mirrors every run to `runs/{run_id}/report.md` in the object store on completion; subagents append one file per iteration via `scripts/progress.sh log` per `progress/README.md` — never edit an existing entry. The lead refreshes this snapshot with `scripts/progress.sh rollup`.

Snapshot (2026-06-18):
- Iterations: `fusion-dispatch-resolver-elementwise` (workstream A — #63 engine `smid_fused_<id>` resolver + `(Elementwise,Elementwise)` fusion), `attention-kernel-and-l1-safety-net` (workstreams C+D — flash-attention tiled kernel for `Op::Attention` + L1 safety net for RMSNorm/RoPE/elementwise/softmax/attention + bf16/tensor-core). All committed (`946fe3c`, `2d0a990`, `20f08b6`); 330 tests passing.
- Last run: L0 · l0-real · Success — $0.02 — cca58490-… (progress-log system validated end-to-end against live vast.ai + B2).
- Next: workstream B (device-resident activations) — the lever that makes fused matmul+epilogue a net win and unblocks `(MatMul,Elementwise)` fusion + the attention GPU dispatch; will land gated behind an env flag so the validated CPU baseline stays the default until GPU validation.

## Read these first

In this order:

1. **[`docs/development/autonomous-loop.md`](docs/development/autonomous-loop.md)** — the day-to-day playbook. Test layer cake, component tags, CLI commands, bright lines.
2. **[`docs/development/vastai-workflow.md`](docs/development/vastai-workflow.md)** — orchestrator flow, persistent-volume layout, heartbeats, cost ceilings.
3. **[`docs/development/object-storage.md`](docs/development/object-storage.md)** — Hetzner Object Storage key layout for everything we write.
4. **[`docs/roadmap/phase-1-exact-spec.md`](docs/roadmap/phase-1-exact-spec.md)** — what's done, what's pending, what the exit bar is.
5. **[`docs/roadmap/README.md`](docs/roadmap/README.md)** — phase × lane grid for the broader plan.

## Bright lines

These are enforced in code, not aspiration. Don't try to work around them:

1. **Never delete a vast.ai persistent volume.** The `Provider` trait has no `delete_volume` method on purpose. `/persistent/{hf_cache,toolkit,smid_cache}` is paid storage; only operator-run `smid storage gc --confirm` may touch it.
2. **Never bypass cost ceilings.** Per-job $1, per-session $20 are checked in `SpendTracker::check`. If you need more, change the campaign YAML.
3. **Never call provider APIs directly.** Always go through `smid orchestrate`. It owns the heartbeat + teardown discipline.
4. **Never run L4 in an iteration loop.** L4 is a release-gate command. Ask before triggering it.
5. **Never edit telemetry record fields in a breaking way.** Old records must remain parseable.
6. **Never skip the failure capture.** The reproducer is what makes the next iteration offline.

## Goals (in priority order)

1. **Correctness** — every emitted kernel matches the CPU reference within tolerance; end-to-end logits match exact-fp16 baseline.
2. **Diagnosis** — every failure captures enough state that the next fix can be made offline, no GPU re-run needed.
3. **Iteration speed** — cheap tests gate expensive tests. Kernel-fix round-trip target: < $0.25.
4. **Regression safety** — dedup + component tagging means a fix re-runs only the slice it changed; the post-fix sweep covers the rest.
5. **Cost discipline** — everything above stays inside the ceilings already in code.

## The loop

```
code change
   ↓
L0/L1 cheap layers run (~$0.30 total)
   ↓
fail? → pull reproducer from Hetzner → `smid replay` offline → propose fix → commit → re-run narrow slice
   ↓
pass? → L2 → L3 → (release-gate approval) → L4
```

## When in doubt

- Ask a human before: running L3 or L4, widening cost ceilings, touching the `Provider` impl, taking any action that could delete `/persistent`, or any architectural change to IR / `Algorithm` trait / engine API.
- Iterate freely on: kernels (L1), engine wiring (gated by L1), bench harness, telemetry, orchestrator internals, docs.

## Useful one-liners

```sh
# Validate a campaign without spending money
smid orchestrate --campaign campaigns/dev-loop.yaml --dry-run

# Narrow run after fixing a specific kernel
smid orchestrate --campaign campaigns/dev-loop.yaml \
    --layer L0 --layer L1 --only-tag kernel:matmul-tensorcore

# Triage report across recent failures
smid telemetry triage --last 50

# Offline replay of a failing reproducer
smid replay --reproducer reproducer.json --weights weights.bin

# Verify a campaign run didn't leak vast.ai instances
smid storage heartbeats --orphan-after-s 120 --orphans-only

# Confirm /persistent survived a teardown (run on the instance)
smid storage volume-inventory --volume-id vol-1 --instance-id i-1
```

## Workspace

- Run `cargo test --workspace --no-fail-fast` to verify (271 tests today).
- The volume is sometimes tight on disk (~1 GiB free is typical mid-iteration). `cargo clean -p smid-cli` frees ~1.5 GiB without rebuilding the rest of the workspace.
- Linker warnings about "older macOS version" from `aws_lc_sys` are noise; safe to ignore.
