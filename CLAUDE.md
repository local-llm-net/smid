# Working on smid as an agent

This file is read automatically by Claude Code at the start of every session in this repo. Treat it as the briefing.

## What smid is

An AOT inference compiler for transformer LLMs. Reads a checkpoint, produces a `.smid` binary that runs faster than vLLM / TRT-LLM / SGLang at exact-equivalent quality, by combining weight specialisation, megakernel fusion, tile-shape autotuning, and (later) approximation.

## Current phase

**Phase 1 — Exact Specialization (v0.2), ~95% complete as of 2026-06-25.**
Workspace: **357 tests passing.** Runtime drives multi-node CPU inference; GPU launch path is wired via cudarc and validated live through L3. The autonomous dev-loop infrastructure (campaign orchestrator, L0–L3 verifiers, replay, triage) is **live** end-to-end against vast.ai + Backblaze B2. **The only remaining Phase-1 gate is the L4 headline benchmark** (Qwen2.5-7B vs vLLM/SGLang on H100); see "L4 status" below.

Object store: **Backblaze B2** (bucket `smid-test`, region `us-west-000`) is the live default. Hetzner still works via `from_hetzner_env()`. `smid storage ping` / `presign` / `upload-binary` / `vastai-orphans` all validated against the live bucket.

vast.ai harness: `cmd_orchestrate` provisions through a generic `VastAiProvider`. Cross-compile pipeline (`Dockerfile.build` + `scripts/build-linux-docker.sh`) produces a Linux smid binary on macOS via OrbStack/Docker; `smid storage upload-binary` publishes it content-addressed; the campaign YAML's `smid_binary_key` references it; the onstart curls a presigned URL, runs `smid component-tests <layer>`, and the host runner pulls failure capture on FAIL / timeout.

Layer support today: **L0–L3 all validated live.** L0 (`smid component-tests smoke`, CPU-only, `python:3.11-slim`), L1 (`smid component-tests kernels --upload-on-failure`, CUDA spot via `any-cuda-spot` + `nvidia/cuda:12.6.0-devel-ubuntu22.04`), L2 fingerprint (two-layer MatMul, passes on CUDA), L3 serve+probe (`smid serve` + `/v1/chat/completions`, three `l3-serve` Successes). **L4** (bench vs vLLM/SGLang; TRT-LLM deferred) is in live shake-out — the onstart path is hardened but no clean measurement yet.

Spend guard rails: `--confirm-spend` is required for live provisioning; `--dry-run` parses + prints the matrix and exits. `SpendTracker` enforces per-job + per-session caps; provider's `provision` has try/destroy-on-error; `terminate_instance` double-DELETEs failed-boot stopped contracts; `smid storage vastai-orphans [--destroy]` is the label-gated leak-detector.

## Progress

Live dev-loop + GPU-run log: see `progress/CURRENT.md` (regenerable; chronological entries in `progress/runs/` and `progress/iterations/`). The orchestrator mirrors every run to `runs/{run_id}/report.md` in the object store on completion; subagents append one file per iteration via `scripts/progress.sh log` per `progress/README.md` — never edit an existing entry. The lead refreshes this snapshot with `scripts/progress.sh rollup`.

Snapshot (2026-06-25):
- **L3 is cleared** — three `l3-serve` Successes (8ceef7e1, f6e2de55, e15de96c) on SmolLM2-135M: download Linux binary + `.smid` artifact, `smid serve`, probe `/health`, hit `/v1/chat/completions`. So Phase 1's only open exit-bar is **L4** (the headline benchmark). Earlier snapshot history (Lanes A–D, the parallelized L2/gpuemu workstream) lives in `progress/iterations/` and the git log.
- **L4 pivot A** (pip-installed baselines — vast.ai disables Docker-in-Docker, so vLLM/SGLang run as background processes in isolated venvs, not sibling containers; TRT-LLM deferred). `smid bench` launches each baseline via a `Process` `LaunchSpec`, probes the OpenAI endpoint, reports throughput/TTFT(p50)/MMLU, fail-hard if a baseline won't come up.
- **L4 live shake-out (2026-06-25, ~$14 total across the campaign's lifetime, all inside ceilings).** A chain of single-bug-per-run failures, each captured offline and fixed without a re-run guess: (1) presigned-curl model fetch stalled at 0 B → `aws s3 cp` (multipart/resumable); (2) vLLM health-timeout 120s→600s; (3) vLLM 0.6.3 crashed on Qwen2.5's YaRN `rope_scaling` (`assert "factor"`) → vLLM 0.6.6; (4) vLLM 0.6.6 crashed on `all_special_tokens_extended` (transformers v5 removed it) → `transformers<5.0` cap in both venvs; (5) run b03f2b1f ($1.76): vast.ai **container restarted** mid `pip install vllm` (silent `--quiet`), no `.FAIL`/no trace, full 3600s hang → onstart hardened: `timeout --signal=KILL` (SIGTERM is ignored by a stalled botocore socket read), idempotent model-fetch skip, `--progress-bar off` (observable install phase). Commits 6e9da27 / d9826f5 / 748dc63.
- **The `transformers<5.0` cap is still UNTESTED live** — run b03f2b1f's restart killed the venv install before the bench ran. The next L4 run (#7, hardened, **operator-approved but deferred** while docs/automation work proceeds) is the first to actually exercise it. The diagnosis channel (per-baseline `/tmp/smid-bench-*.log` upload in `fail_capture`) is what made each root-cause offline; keep it.
- Open items: rotate the vast.ai token + B2 application key (exposed in a prior session transcript); the onstart.log **success-path** capture is still confirmation-only (FAIL-path works — that's the one that matters); gpuemu adoption remains a deferred decision (`docs/development/gpuemu-integration.md`).

## Read these first

In this order:

1. **[`docs/development/autonomous-loop.md`](docs/development/autonomous-loop.md)** — the day-to-day playbook. Test layer cake, component tags, CLI commands, bright lines.
2. **[`docs/development/dev-loop-automation.md`](docs/development/dev-loop-automation.md)** — the Claude operating model: lead + fan-out subagents, the decide-vs-ask matrix, semi-autonomous batches, resumability. Read before driving more than one fix or spawning subagents.
3. **[`docs/development/vastai-workflow.md`](docs/development/vastai-workflow.md)** — orchestrator flow, persistent-volume layout, heartbeats, cost ceilings.
4. **[`docs/development/object-storage.md`](docs/development/object-storage.md)** — Hetzner Object Storage key layout for everything we write.
5. **[`docs/roadmap/phase-1-exact-spec.md`](docs/roadmap/phase-1-exact-spec.md)** — what's done, what's pending, what the exit bar is.
6. **[`docs/roadmap/README.md`](docs/roadmap/README.md)** — phase × lane grid for the broader plan.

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

- Run `cargo test --workspace --no-fail-fast` to verify (357 tests today).
- The volume is sometimes tight on disk (~1 GiB free is typical mid-iteration). `cargo clean -p smid-cli` frees ~1.5 GiB without rebuilding the rest of the workspace.
- Linker warnings about "older macOS version" from `aws_lc_sys` are noise; safe to ignore.
