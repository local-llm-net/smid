# Autonomous Dev Loop — Agent Playbook

This is the canonical guide for an agent (Claude Code or otherwise) working on smid. It describes the verify → diagnose → fix → re-verify loop, the tools available to drive it, and the bright lines you must not cross.

If you're picking this up cold, read this doc first, then [vastai-workflow.md](vastai-workflow.md) and [object-storage.md](object-storage.md). The roadmap in [`docs/roadmap/`](../roadmap/) is the long-form context; this doc is the day-to-day reference.

Once you're driving more than one fix in a session — or spawning subagents, or running an unattended batch — read [dev-loop-automation.md](dev-loop-automation.md): the lead/subagent operating model, the decide-vs-ask matrix, semi-autonomous batches, and how the progress journal makes any session resumable. This doc is the *loop*; that one is *who drives it and how far unattended*.

---

## 1. What we're optimising

| Goal | Why it comes first | How to tell you're winning |
|---|---|---|
| **Correctness** | Every emitted kernel matches the CPU reference; end-to-end logits match exact-fp16 within tolerance. | L1 verifier green; L2 fingerprint matches reference; MMLU drop < 0.1%. |
| **Diagnosis** | Every failure captures enough state that the fix can happen offline. | `smid replay --reproducer …` reproduces the failure locally. |
| **Iteration speed** | Cheap tests gate expensive tests. Kernel-fix round-trip target: < $0.25. | L0/L1 catch most regressions; L3/L4 stay out of the inner loop. |
| **Regression safety** | A fix only re-runs the slice it changed; the post-fix sweep covers the rest. | `--only-tag` filter narrows to changed components; pre-merge sweep at L1+L2 is green. |
| **Cost discipline** | None of the above is allowed to break the $1/job, $20/session ceilings. | `smid telemetry summary` rolls up actual spend; ceilings are enforced in code. |

---

## 2. The test layer cake

Layers run cheapest first; failure short-circuits the more expensive layers above. Per-layer budgets are baked into `TestLayer::budget_usd()` / `wall_s()` and the campaign job clamps to the smaller of (layer budget, campaign budget).

| Layer | Question it answers | Budget (USD) | Wall (s) | Runs when |
|---|---|---|---|---|
| **L0 smoke** | Connect, compile a 2-layer module, run one forward, exit 0. | 0.02 | 60 | every push |
| **L1 per-kernel** | Each emitted kernel matches CPU reference across random shapes/dtypes. | 0.75 | 600 | every change touching codegen |
| **L2 fingerprint** | Node-by-node logits match a reference run on a real model. | 1.50 | 1200 | nightly + kernel/engine changes |
| **L3 end-to-end** | Full model produces the right tokens; MMLU drop stays under 0.1%. | 3.00 | 1800 | nightly + selection / runtime changes |
| **L4 benchmark** | Beats vLLM / TRT-LLM / SGLang at claimed quality on the workload matrix. | 10.0 | 7200 | release gates only |

L0–L2 are the bulk of "is it broken?" iteration. L4 is the Phase 1 exit-criteria run; you should never start it without explicit operator approval.

---

## 3. Component-tag taxonomy

Every job carries zero or more component tags. A fix tagged `kernel:matmul-tensorcore` re-runs only jobs touching that tag. The canonical set lives in `smid_orchestrate::layer::tag` (constants); the full list:

- `kernel:matmul-naive`, `kernel:matmul-tensorcore`, `kernel:matmul-const-folded`
- `kernel:contract-1d`, `kernel:contract-nd`
- `kernel:softmax`, `kernel:norm`, `kernel:rope`, `kernel:gather`, `kernel:reduce`
- `engine:exec_matmul`, `engine:exec_const_folded`, `engine:run_module`
- `runtime:scheduler`, `runtime:continuous_batching`, `runtime:server_http`
- `selection:cost_model`, `selection:applicability`
- `analysis:weight_structure`, `analysis:sensitivity`
- `bench:harness`, `bench:mmlu`, `bench:process_baselines` (the live L4 tag — baselines run as processes, not containers; the `bench:docker_baselines` constant in `layer.rs` predates pivot A and is being retired)

When you add a new component, add a tag constant in the same PR and tag the relevant L1/L2 cases.

---

## 4. The loop, in detail

```
code change
   │
   ▼
smid_git_sha bumps → dedup invalidated for affected components
   │
   ▼
L0/L1 run (cheap, fast)
   │
   ├── pass → L2 → L3 → (release gate) → L4
   │
   └── fail ─► failure capture written to Hetzner
                  │
                  ▼
              you read it
                  │
                  ▼
              propose fix offline (no GPU)
                  │
                  ▼
              apply, commit to working branch
                  │
                  ▼
              re-run only the affected slice
```

### 4.1 Trigger a campaign

```
$ smid orchestrate --campaign campaigns/dev-loop.yaml --dry-run \
    --layer L0 --layer L1 --only-tag kernel:matmul-const-folded
$ smid orchestrate --campaign campaigns/dev-loop.yaml --preflight \
    --layer L0 --layer L1 --only-tag kernel:matmul-const-folded
```

`--dry-run` validates the matrix and prints the planned jobs without reading
credentials. `--preflight` then performs read-only storage and Vast checks:
immutable inputs must exist in the campaign bucket, a configured volume must
belong to the account, no earlier smid-labelled instance may still be active,
capacity must match the exact live query, and the projected full-wall spend is
printed. Only an explicitly approved invocation with `--confirm-spend` can
provision.

A minimal `campaigns/dev-loop.yaml`:

```yaml
name: dev-loop
models:    ["meta-llama/Llama-3.1-8B-Instruct"]
gpus:      ["h100-sxm-80gb"]
workloads: ["chat-mixed"]
layers:    ["L0", "L1", "L2"]
component_tags: ["kernel:matmul-const-folded", "engine:run_module"]
max_cost_per_job_usd: 0.75
max_cost_per_session_usd: 5.0
allow_on_demand: false
region: fsn1
# Optional existing Vast volume. Never created/deleted by the orchestrator.
# volume_id: "12345"
```

For an L3/L4 model-family batch, map every model label to its own immutable
compiled artifact. The singular `smid_model_key` remains valid only for a
single-model campaign:

```yaml
models: ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
layers: ["L4"]
smid_model_keys:
  meta-llama/Llama-3.1-8B-Instruct: artifacts/model-weights/aa/<64-hex-blake3>
  Qwen/Qwen2.5-7B-Instruct: artifacts/model-weights/bb/<64-hex-blake3>
```

The parser rejects unknown/missing entries before credentials are read. Live
preflight then checks every distinct artifact in the selected bucket, and the
per-cell key participates in the execution hash so dedup cannot cross models.
Generate the mapping from the compiled products instead of copying hashes by
hand:

```sh
smid storage model-manifest \
  --model 'meta-llama/Llama-3.1-8B-Instruct=build/llama/model.smid' \
  --model 'Qwen/Qwen2.5-7B-Instruct=build/qwen/model.smid'

# After publishing each missing content-addressed file, make remote presence a gate:
smid storage model-manifest --verify-remote \
  --model 'meta-llama/Llama-3.1-8B-Instruct=build/llama/model.smid' \
  --model 'Qwen/Qwen2.5-7B-Instruct=build/qwen/model.smid'
```

The command stream-hashes large files, validates the current archive schema,
requires the declared model ID to equal the embedded serving ID, and rejects
missing tokenizer/chat-template assets. It reports every invalid input in one
pass so its failures form a complete rebuild/publication queue.

Build the family set itself with the bounded matrix compiler:

```sh
smid compile-matrix \
  --model 'Qwen/Qwen2.5-0.5B-Instruct=checkpoints/qwen' \
  --model 'TinyLlama/TinyLlama-1.1B-Chat-v1.0=checkpoints/tinyllama' \
  --model 'microsoft/Phi-3-mini-4k-instruct=checkpoints/phi3' \
  --target h100-sxm-80gb --out build-family --jobs 2
```

`--dry-run` resolves every stable per-model output path without starting a
compiler. Valid existing archives are reused and stream-verified; invalid
existing outputs fail closed unless `--force` is explicit. Cells run in
separate processes with a hard 1–4 worker bound, failures are collected across
the batch, and successful cells produce one campaign-ready `smid_model_keys`
map without re-hashing the archives.

### 4.2 Read failures

```
$ smid telemetry triage --last 50
$ smid telemetry economics --last 200 --group-by model
```

`triage` ranks component tags by failure-rate × volume × spend. `economics`
reports spend per acceptance-qualified result and shows missing model-family
evidence without counting legacy ungated L4 completions as successes. Use both
views to pick the highest-leverage fix and size the next batch.

For a specific failed run:

```
$ smid storage list --prefix runs/<run_id>/
runs/<run_id>/capture.json
runs/<run_id>/kernel-diff.json
runs/<run_id>/logs/stdout.txt
runs/<run_id>/logs/stderr.txt
runs/<run_id>/reproducer.json
```

Pull the reproducer:

```
$ aws s3 cp s3://$HETZNER_S3_BUCKET/runs/<run_id>/reproducer.json . \
    --endpoint-url $HETZNER_S3_ENDPOINT
```

### 4.3 Replay offline

```
$ smid replay --reproducer reproducer.json --weights weights.bin
# Replay reproducer.json
- op: MatMul
- shape: [1, 4096, 4096]
- dtypes: ["f32", "f32", "f32"]
- weight_hash: …
- input_hash:  …
- compare: max_abs=1.23e-1 max_rel=8.7e-3 → FAIL
- first 32 mismatches:
  idx=0  smid=0.50 ref=0.62 abs=0.12 rel=0.19
  …
```

This is the offline-fix primitive. No GPU required — the engine runs through the CPU fallback, and the reproducer carries enough state to deterministically reproduce the bug.

### 4.4 Apply the fix, narrow the re-run

After committing the fix on a working branch:

```
$ smid orchestrate --campaign campaigns/dev-loop.yaml \
    --layer L0 --layer L1 \
    --only-tag <the tag the fix touched>
```

Dedup invalidates automatically (because `smid_git_sha` changed). Only jobs matching the tag run.

### 4.5 Regression sweep before merging

Once the narrow re-run is green:

```
$ smid orchestrate --campaign campaigns/regression.yaml --layer L1 --layer L2
```

`regression.yaml` is the broader matrix (all kernels, several models, both H100/H200). Compare the triage report against the previous green baseline before merging.

---

## 5. Bright lines (do not cross)

1. **Never delete a vast.ai persistent volume.** The `Provider` trait has no `delete_volume` method on purpose. Only operator-run `smid storage gc --confirm` may remove anything from `/persistent`, and even that prompts for a diff.
2. **Never bypass the cost ceilings.** Per-job ($1) and per-session ($20) are enforced in `SpendTracker::check`. If a fix needs higher limits, change the campaign YAML, not the code.
3. **Never call provider APIs directly.** Always go through `smid orchestrate`. The orchestrator is what wires up heartbeats, dedup, and termination; calling vast.ai directly leaks instances.
4. **Never run L3/L4 in an iteration loop.** L4 is a release-gate command. If you're tempted, run L1+L2 with a tighter filter instead.
5. **Never skip the failure capture.** If you change the runner, make sure `FailureStore::put_capture` still fires on non-success outcomes. The capture is the only thing that lets the next iteration be offline.
6. **Never edit telemetry record fields in a breaking way.** Old records must remain parseable; new fields are additive with `#[serde(default)]`.

---

## 6. CLI reference (today)

| Command | Purpose |
|---|---|
| `smid orchestrate --campaign foo.yaml --dry-run [--layer …] [--only-tag …]` | Validate and print the offline campaign plan. |
| `smid orchestrate --campaign foo.yaml --preflight [--layer …] [--only-tag …]` | Read-only artifact, account-resource, volume, offer, and cost validation. |
| `smid orchestrate --campaign foo.yaml --confirm-spend …` | Provision an explicitly approved campaign under its hard ceilings. |
| `smid storage list --prefix runs/` | List object keys under a prefix. |
| `smid storage heartbeats [--orphan-after-s N] [--orphans-only]` | Inspect live instances or just orphans. |
| `smid storage volume-layout [--root /workspace]` | Show the protected paths the gc must never touch. |
| `smid storage volume-inventory --volume-id <id> --instance-id <id> [--no-upload]` | Snapshot `/persistent` to `inventory/<volume_id>/<ts>.json`. |
| `smid telemetry summary --last N` | Markdown table of the N most recent runs. |
| `smid telemetry triage --last N [--upload]` | Component-tag ranked failure dashboard. |
| `smid replay --reproducer foo.json [--weights w.bin]` | Reproduce a failure offline against the CPU reference. |
| `smid ingest / analyze / select / compile / serve / eval / bench` | The compiler + runtime pipeline (see [`local-development.md`](local-development.md)). |

---

## 7. Crate map

| Crate | What it owns |
|---|---|
| `smid-ir`      | IR types, archive format, `.smid` binary container. |
| `smid-ingest`  | safetensors/GGUF → IR. |
| `smid-analysis` | weight structure, sensitivity (synthetic + empirical-via-closure), bundles. |
| `smid-algorithms` | `Algorithm` trait, exact + approximate impls, cost/error models, `Context::allow_unvalidated_approx`. |
| `smid-selection` | greedy selector; `select_with_context` for opt-in flags. |
| `smid-codegen-cuda` | CUDA kernel emitter, megakernel fusion, WMMA tensor-core path, constant-folded matmul. |
| `smid-codegen-cpu` | CPU C/intrinsics emitter. |
| `smid-runtime` | `Engine`, scheduler, paged KV cache, OpenAI-compatible HTTP server; `run_module_with_observer` for L2 fingerprints. |
| `smid-bench`   | Docker-orchestrated baseline runner, HTTP MMLU eval, smid-vs-baseline speedup. |
| `smid-eval`    | MMLU questions + scoring, quality fingerprint, **`ModuleFingerprint`** (L2). |
| `smid-storage` | Hetzner Object Storage client, dedup index, heartbeat, failure capture, reproducer schema. |
| `smid-orchestrate` | Campaign YAML, `TestLayer` + tag taxonomy, cost ceilings, idle watchdog, orphan detector, volume layout, triage report. |
| `smid-component-tests` | L0 smoke, L1 per-kernel verifier, L2 module fingerprint capture. |
| `smid-dispatcher` | Older provider/queue scaffolding; new work lands in `smid-orchestrate`. |
| `smid-cli`     | The `smid` binary. |
| `vastai-client` | Generated REST client. |

---

## 8. Current status (2026-06-25)

- Phase 1 is ~95% complete (**357 workspace tests pass**). The `VastAiProvider` is wired and live; the orchestrator drives real instances on vast.ai + Backblaze B2.
- **L0–L3 are all validated on real silicon.** L0 smoke, L1 per-kernel, L2 two-layer-MatMul fingerprint, and L3 serve+probe (`smid serve` + `/v1/chat/completions`, three `l3-serve` Successes on SmolLM2-135M) all pass live.
- **The only open Phase-1 exit-bar is L4** — the headline benchmark (Qwen2.5-7B vs vLLM + SGLang on H100; TRT-LLM deferred). It's in live shake-out: the onstart install+fetch+bench path is hardened against a string of single-bug-per-run failures (model-fetch stall, baseline health-timeout, vLLM/transformers version skew, a vast.ai container restart), but no clean measurement has landed yet. See CLAUDE.md's "Snapshot" for the per-run detail and `progress/runs/` for the journal.
- **L4 runs on pivot A**: vast.ai disables Docker-in-Docker, so the baselines pip-install into isolated venvs (`/opt/vllm-venv`, `/opt/sglang-venv`) and run as background processes sharing the GPU with smid — `smid bench` launches each via a `Process` `LaunchSpec`, not a sibling container.
- Phase 2 prep that's already landed: `Context::allow_unvalidated_approx` flag with CLI opt-in (`smid compile --experimental-approx`), `analyze_empirical` for closure-driven sensitivity, `ModuleFingerprint` for per-op divergence diagnosis.

See [phase-1-exact-spec.md](../roadmap/phase-1-exact-spec.md) for the canonical phase status.

---

## 9. When to ask a human

| Situation | Action |
|---|---|
| You want to run L3/L4. | Surface the plan + estimated cost; wait for approval. |
| The fix touches IR, `Algorithm` trait, selection logic, or the engine's public API. | Open a PR draft and ask for review before merging. |
| A campaign hits the session ceiling. | Stop, surface the spend so far, ask whether to widen the ceiling or narrow the matrix. |
| Two consecutive volume inventories disagree on `/persistent`. | Stop everything. This is a paid-storage leak. Surface immediately. |
| The vast.ai provider impl needs to be written. | Bring up the design before writing it — it's the one place where a bug can silently spend money. |

For everything else, iterate freely. The bright lines in §5 are what keeps that safe.
