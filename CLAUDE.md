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

Snapshot (2026-06-22):
- Iterations: `fusion-dispatch-resolver-elementwise` (workstream A), `attention-kernel-and-l1-safety-net` (workstreams C+D), `workstream-b-device-activations` (B landed, gated behind `SMID_DEVICE_ACTIVATIONS=1`), `workstream-b-gpu-validated` (B's matmul device path GPU-validated on a real CUDA box). All committed; 330+ tests passing, flag-off baseline bit-identical.
- Last run: L1 · l1-real · Success — $0.02 — 2e8d204f-… — 4/4 MatMul cases passed on CUDA with `SMID_DEVICE_ACTIVATIONS=1` (`engine target=Cuda kernels_loaded=1`). The follow-up surfaced four fixes (all committed): `emit_and_compile_with_target` now emits the `smid_kvwrite` helper it lists in `kernel_names` (else `CUDA_ERROR_NOT_FOUND`), onstart script reports failures honestly (no more false-success masking glibc/layer failures), `Dockerfile.build` uses `rust:1.85-bullseye` for a portable binary (glibc 2.31), campaign points at it + ubuntu22.04.
- Next: expand the L1 component-tests CLI suite beyond the 4 f32 MatMul cases to cover the RMSNorm / Elementwise / RoPE / Softmax / Attention device arms (constructors exist; `cmd_component_tests_kernels` doesn't run them yet — only matmul is GPU-validated today). GPU `rsqrtf`/`expf`/`tanhf` get exercised there; bump the 1e-5 tolerance to ~5e-5 ONLY if a GPU run shows a miss. Then re-enable the held `(MatMul,Elementwise)` fusion rule + GPU-launch `smid_fused_<head>` (reconcile `emit_fused_matmul_inline` W indexing to HF `(n,k)` W^T, `fused_kernels.rs:283-331`). Rotate the vast.ai token + B2 application key (exposed in a prior session transcript).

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
