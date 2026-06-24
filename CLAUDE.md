# Working on smid as an agent

This file is read automatically by Claude Code at the start of every session in this repo. Treat it as the briefing.

## What smid is

An AOT inference compiler for transformer LLMs. Reads a checkpoint, produces a `.smid` binary that runs faster than vLLM / TRT-LLM / SGLang at exact-equivalent quality, by combining weight specialisation, megakernel fusion, tile-shape autotuning, and (later) approximation.

## Current phase

**Phase 1 — Exact Specialization (v0.2), ~92% complete as of 2026-06-10.**
Workspace: **342 tests passing.** Runtime drives multi-node CPU inference; GPU launch path is wired via cudarc and the harness can now drive real L0/L1 component-tests on a vast.ai box. The autonomous dev-loop infrastructure (campaign orchestrator, L0–L2 verifiers, replay, triage) is **live** end-to-end against vast.ai + Backblaze B2.

Object store: **Backblaze B2** (bucket `smid-test`, region `us-west-000`) is the live default. Hetzner still works via `from_hetzner_env()`. `smid storage ping` / `presign` / `upload-binary` / `vastai-orphans` all validated against the live bucket.

vast.ai harness: `cmd_orchestrate` provisions through a generic `VastAiProvider`. Cross-compile pipeline (`Dockerfile.build` + `scripts/build-linux-docker.sh`) produces a Linux smid binary on macOS via OrbStack/Docker; `smid storage upload-binary` publishes it content-addressed; the campaign YAML's `smid_binary_key` references it; the onstart curls a presigned URL, runs `smid component-tests <layer>`, and the host runner pulls failure capture on FAIL / timeout.

Layer support today: **L0** (`smid component-tests smoke`, CPU-only, `python:3.11-slim` image) and **L1** (`smid component-tests kernels --upload-on-failure`, CUDA-capable spot via `any-cuda-spot` SKU + `nvidia/cuda:12.6.0-devel-ubuntu22.04`). L2 fingerprint, L3/L4 bench against vLLM/SGLang/TRT-LLM remain.

Spend guard rails: `--confirm-spend` is required for live provisioning; `--dry-run` parses + prints the matrix and exits. `SpendTracker` enforces per-job + per-session caps; provider's `provision` has try/destroy-on-error; `terminate_instance` double-DELETEs failed-boot stopped contracts; `smid storage vastai-orphans [--destroy]` is the label-gated leak-detector.

## Progress

Live dev-loop + GPU-run log: see `progress/CURRENT.md` (regenerable; chronological entries in `progress/runs/` and `progress/iterations/`). The orchestrator mirrors every run to `runs/{run_id}/report.md` in the object store on completion; subagents append one file per iteration via `scripts/progress.sh log` per `progress/README.md` — never edit an existing entry. The lead refreshes this snapshot with `scripts/progress.sh rollup`.

Snapshot (2026-06-24):
- Iterations: `fusion-dispatch-resolver-elementwise` (A), `attention-kernel-and-l1-safety-net` (C+D), `workstream-b-device-activations` / `workstream-b-gpu-validated` (B), `device-chain-gpu-validated`, `fused-matmul-epilogue-gpu-validated` (all per the 2026-06-22 snapshot); then today's parallelized workstream — `onstart-log-reconciled` (root-cause subagent found my stdin-upload change was the regression; reverted to HEAD's proven local-file form + added immediate-fetch + `mirror_report` embedding), `bench-p50` (Slice B: TTFT/throughput now p50 across `measured_runs`; +4 tests), `l4-campaign-draft` (Slice D: `campaigns/l4-bench.yaml`, release-gated draft), `l2-fingerprint-gpu-validated` (Slice A: 2-layer MatMul fingerprint passes on CUDA after fixing the glibc build), `gpuemu-integration-note` (`docs/development/gpuemu-integration.md` — analysis of adopting Skelf-Research/gpuemu, decision deferred). All committed; **349 tests passing**, flag-off baseline bit-identical.
- Last run: **L2 · l2-real · Success — $0.0029 — 7f7b5042-… — 109s**. The two-layer MatMul fingerprint (`A → MatMul(W0) → MatMul(W1) → C`, n=4/8/16) passes cleanly on the new binary — the per-node GPU path is intact across this round's non-engine commits; no fingerprint divergence, no tolerance bumps. (L2 modules are MatMul→MatMul, so the `(MatMul,Elementwise)` fusion rule can't fire here — fusion stays validated at L1.) **Build fix:** the first L2 attempt (dfababb1, $0.0051) failed with `GLIBC_2.38 not found` — a native host build (glibc 2.39) won't load on the ubuntu-22.04 box (glibc 2.35). Rebuilt via `scripts/build-linux-docker.sh` inside `rust:1.85-bullseye` (glibc 2.30 ≤ every target image per `Dockerfile.build`) → binary `f75f65a1…`; `l2-real.yaml` points at it.
- Next: the onstart.log success-path capture is still "not captured" even with immediate-fetch + local-file upload (the FAIL-path capture works — that's the channel that matters for debugging; the success-path log is confirmation-only; the deferred fix is a host-minted presigned-PUT URL per the root-cause report). **Open decision** (deferred): adopt gpuemu per `docs/development/gpuemu-integration.md` (Phase 0 dogfood its PTX lint as a fusion perf-regression gate → Phase 1 Rust client + transformer op schemas → … → Phase 3 a functional PTX interpreter enabling local $0 L1 iteration), or continue the Phase-1 exit path — **L3 serve+probe** (`campaigns/l3-serve.yaml`, SmolLM2-135M, a100-sxm-40gb, $0.50 ceiling) is the next gate but is a bright line: **ask the operator before running**. Rotate the vast.ai token + B2 application key (exposed in a prior session transcript).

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

- Run `cargo test --workspace --no-fail-fast` to verify (342 tests today).
- The volume is sometimes tight on disk (~1 GiB free is typical mid-iteration). `cargo clean -p smid-cli` frees ~1.5 GiB without rebuilding the rest of the workspace.
- Linker warnings about "older macOS version" from `aws_lc_sys` are noise; safe to ignore.
