# Failure Catalog — smid GPU dev-loop

A curated record of every non-trivial failure hit while standing up smid's
autonomous GPU dev-loop and the L4 benchmark. Each case is written to stand on
its own: **symptom → false leads → root cause → fix → the transferable lesson.**

Why keep this. Two reasons. (1) *Diagnosis is goal #2* of the project — every
failure that's captured well enough to fix offline is worth writing down so the
next one is faster. (2) These cases are reusable content: most are not
smid-specific at all — they're about renting GPUs without leaking money,
debugging a process you can't SSH into, and pinning an LLM-serving stack that
moves under you. The "Reusable as" tag on each cluster points at where it
travels.

> Provenance: distilled from the agent memory log + the git history
> (`af3c16d`…`748dc63` for the L4 arc). Run ids and dollar figures are the real
> ones from `progress/runs/`. Nothing here is hypothetical.

---

## How to read a case

- **Symptom** — what was observed, before any understanding.
- **False leads** — theories that were investigated and were *wrong*. These are
  the most valuable part: they're the time-sinks the next person can skip.
- **Root cause** — the actual mechanism, verified.
- **Fix** — what changed (commit where relevant).
- **Lesson** — the one transferable sentence.

---

## Cluster 1 — Renting GPUs without leaking money

> **Reusable as:** a talk/post on the money-safety invariants of driving a spot
> GPU marketplace from code. The theme: *the cloud API will lie to you, and the
> lies cost dollars per hour.*

### 1.1 `success: false` — with a live, billable contract

- **Symptom.** Every L4 `create_instance` call returned `{"success": false,
  "new_contract": 42499048, "instance_api_key": "..."}`. The client bailed on the
  false flag. Later an orphan scan found **5 billable instances**, one `running`
  at $2.32/hr — instances we'd "failed" to create and then abandoned.
- **False leads.** "success=false means no instance was made, nothing to clean
  up." Wrong — and expensive.
- **Root cause.** vast.ai's `success` flag does not mean "a contract was
  allocated." `new_contract` is the real source of truth; a contract can be live
  and billing while `success` is false.
- **Fix** (`fd7f82a`). `interpret_create_response` treats `new_contract` as
  authoritative — returns the contract id whenever it's present (warns if the
  flag disagrees), bails only when no contract exists. Pure function, unit-tested.
- **Lesson.** When an API's "success" boolean and its "here's your resource id"
  field disagree, **the resource id wins** — bailing on the flag leaks the
  resource. (Bonus footgun: the raw create body carries a per-instance
  `instance_api_key` — a credential. Never log the raw body.)

### 1.2 The instance that allocates but never boots (`disk_gb` cap)

- **Symptom.** L4 instances on `h100-sxm-80gb` landed in `stopped` and never
  reached `running` — yet the same SKU had booted fine the day before.
- **Root cause.** `disk_gb` was raised to 200 (to fit two venvs + HF cache +
  model). It exceeded the host's allocatable disk. vast.ai **still allocates the
  contract** (so `new_contract` is present — see 1.1) but the instance never
  boots. 200 GB stopped; 16 GB booted on the identical SKU.
- **Fix** (`fd7f82a`). `disk_gb: if L4 { 80 } else { 16 }` — 80 fits the ~55 GB
  install chain with margin while staying under the host cap.
- **Lesson.** A resource request that's too big doesn't fail loudly — it
  **half-succeeds**: you pay for an allocation that can't run. When a box won't
  boot, drop the resource ask before suspecting your image or onstart.

### 1.3 The orphan reaper that killed a live run

- **Symptom.** Ran `smid storage vastai-orphans --destroy` to clean up what
  looked like a leak. It destroyed instance `42523310` — which was a **different
  session's still-running** orchestrate (run `27523c54`), mid `pip install`. That
  orphaned orchestrator then polled to its 3600s wall and reported a $2.02 loss.
- **False leads.** "No orchestrator is running in *my* context, so this
  `smid-*`-labelled instance is a leak."
- **Root cause.** The orphan scan is label-gated but **session-blind**. It sees
  vast.ai state, not the local task graph; a background `smid orchestrate` in
  another session (or a detached shell) is invisible to it.
- **Fix.** Procedure, not code: before `--destroy`, check for live
  orchestrators (`ps -ef | grep 'smid orchestrate'`, the task list). Plain
  `vastai-orphans` (list-only) is always safe.
- **Lesson.** A "leak detector" that can't see in-flight owners will eventually
  reap a live job. Cross-check against the owner set before any destroy — or scope
  the destroy to ids the detector can *prove* are unowned.

---

## Cluster 2 — Debugging a process you can't SSH into

> **Reusable as:** a post on observability for ephemeral, torn-down-on-failure
> compute. The theme: *if the box dies on failure, the only evidence is what it
> shipped out before dying — so the instrumentation has to lead the work, not
> follow it.*

### 2.1 The 60-minute blind hang (uploader placement)

- **Symptom.** L4 runs hung to the 60-min wall with `onstart.log: absent` — even
  *after* a periodic log-uploader was added specifically to prevent blind hangs.
- **False leads.** B2 lifecycle deleting the log; the `|| true` swallowing an
  upload error; the dual-uuid bug (case 2.2) — all chased, none the cause here.
- **Root cause.** The uploader was placed in the script **after** the 15 GB model
  fetch. The hang was *in* the fetch. The instrumentation meant to observe the
  hang never started, because the hang was upstream of it.
- **Fix** (`3830649`). Start the uploader immediately after the `.STARTED`
  beacon — before the first network fetch it's meant to instrument — and bound
  the fetches with `curl --max-time`.
- **Lesson.** Instrumentation must start **upstream of the first thing it's meant
  to watch.** "Absent log + present start-beacon" means the hang is before the
  logger starts — not a transport problem.

### 2.2 `onstart.log not captured` — the dual-uuid

- **Symptom.** Every *successful* run reported "onstart.log not captured for this
  run," even though the run worked.
- **False leads.** B2 versioning/lifecycle deleting the object (a *prior* version
  of this very memory concluded this — it was wrong); the `|| true` masking a
  failed upload.
- **Root cause.** Two `run_id`s. `cmd_orchestrate` minted one (used for
  `$SMID_RUN_ID`, the `.OK`/`.FAIL`/`logs/` keys); `orchestrator::run_job` minted
  a **second** (used for the success-path fetch + telemetry). The box wrote
  `onstart.log` under id A; the orchestrator looked under id B → 404 → "not
  captured." The same split poisoned every telemetry record's `git_sha` with a
  fresh uuid, breaking run→commit correlation.
- **Fix** (`9890846`). `run_job` takes the caller's `run_id` (one id
  everywhere); `git_sha` is the real `git rev-parse --short HEAD`. Verified on L3
  run `8ceef7e1`: report embeds the full 9893-byte log vs the old 897-byte "not
  captured."
- **Lesson.** When an artifact is "missing," check whether the writer and the
  reader agree on the **key** before suspecting the store. A second id-minting
  code path is a silent 404 factory.

### 2.3 The container that restarted mid-install (and SIGTERM that wouldn't kill)

- **Symptom.** L4 run `b03f2b1f` hit the full 3600s wall at $1.76, no `.FAIL`, no
  useful trace. The log showed the onstart *restarting from the top* three times,
  each time stalling the model re-fetch at exactly 2.8 GiB.
- **Root cause.** Two compounding mechanisms. (1) The vast.ai **container
  restarted** mid `pip install vllm` (~11 min in) — a host-level event with zero
  log trace, and the install was silent (`pip --quiet`), so the 11-minute window
  looked like nothing. (2) On the re-run, the stalled `aws s3 cp` was wrapped in
  `timeout 1500` — but the default `SIGTERM` is **ignored by botocore's
  C-level socket read**, so the timeout couldn't kill it. No clean exit → the
  EXIT trap never fired → no `.FAIL` → the orchestrator polled the full hour.
- **Fix** (`748dc63`). `timeout --signal=KILL` (uncatchable) so a stall actually
  dies; idempotent model fetch (skip if the 15 GB file is already complete, so a
  restart doesn't re-trigger the stall); drop `pip --quiet` for `--progress-bar
  off` so the install phase is observable next time.
- **Lesson.** Three at once: (a) a timeout is only as good as the signal it
  sends — `SIGTERM` is advisory and a blocked syscall ignores it; reach for
  `SIGKILL` when you need a guarantee. (b) Silent long-running steps are blind
  spots; make them emit. (c) Make expensive fetches **idempotent** so an
  involuntary restart is cheap, not a re-stall.

---

## Cluster 3 — Pinning an LLM-serving stack that moves under you

> **Reusable as:** a post on dependency archaeology for the 2024–2026
> vLLM/SGLang/transformers ecosystem. The theme: *"pip install vllm==X" is not
> reproducible — the transitive deps drift, and the model config formats drift
> too.* Each of these was one paid GPU run to discover.

### 3.1 vLLM 0.6.3 can't parse Qwen2.5's `rope_scaling`

- **Symptom.** vLLM never reached `/health`; the 600s baseline health-timeout
  fired every run. Looked like a slow model download.
- **Root cause** (found via per-baseline log capture — see "the meta-lesson"
  below). vLLM 0.6.3 crashes at startup: `assert "factor" in rope_scaling`
  (`AssertionError`). Qwen2.5-7B's config uses a YaRN `rope_scaling` format that
  vLLM 0.6.3 can't parse. It never started serving.
- **Fix** (`6e9da27`). vLLM 0.6.3 → 0.6.6 (Qwen2.5 support landed in 0.6.4+).
- **Lesson.** A health-check timeout is a *symptom*, not a diagnosis. "Slow to
  start" and "crashed at startup" look identical from the outside — you need the
  process's own stderr to tell them apart.

### 3.2 vLLM 0.6.6 crashes on `all_special_tokens_extended` (transformers v5)

- **Symptom.** With 0.6.6, the rope_scaling crash was gone — and vLLM crashed one
  step later, in tokenizer init: `AttributeError: Qwen2Tokenizer has no attribute
  all_special_tokens_extended`.
- **Root cause.** `pip install vllm==0.6.6` with no constraint pulls the *latest*
  `transformers` (v5 by mid-2026). transformers v5 **removed**
  `all_special_tokens_extended` (huggingface/transformers#40936), which vLLM 0.6.6
  (Dec-2024 era) still references. The pinned package was fine; its unpinned
  transitive dep was not.
- **Fix** (`d9826f5`). Cap `transformers<5.0` in both baseline venvs. (vLLM only
  needs `>=4.45`, so the cap is safe.)
- **Lesson.** Pinning the top-level package is **not** pinning the environment.
  An old serving framework + a new `transformers` is a forward-compatibility
  minefield; constrain the framework's heavy transitive deps explicitly.

### 3.3 `sglang[srt]` pins flashinfer, which isn't on PyPI

- **Symptom.** Run `0e7d6286` ($0.86): `ERROR: No matching distribution found for
  flashinfer==0.1.6`.
- **Root cause.** SGLang's `srt` extra pins `flashinfer==0.1.6`, which is
  published **only** at flashinfer's own wheel index (cu121/torch2.4), not PyPI.
- **Fix** (`5edc1f3`). Pass `--find-links
  https://flashinfer.ai/whl/cu121/torch2.4/flashinfer/` to the SGLang install.
- **Lesson.** GPU-stack packages often live on vendor wheel indices keyed by
  CUDA/torch version. A bare `pip install` will never find them; the index URL is
  part of the dependency spec.

**The meta-lesson for Cluster 3.** None of these were diagnosable from smid's
side — only from the baseline's own stderr. The unlock was extending
`fail_capture` to upload `/tmp/smid-bench-*.log` (each baseline's process log) to
B2 on failure (`ea85ba0`). Because the box is destroyed on failure, **the log is
unrecoverable after the fact** — it had to be shipped out *as part of the failure
path*. Every Cluster-3 root cause came from that one log.

---

## Cluster 4 — When the platform says no (vendor-constraint pivots)

> **Reusable as:** a post on designing around a hard platform constraint you
> discover late. The theme: *the architecture you approved can become impossible;
> the cheap move is to find the constraint before you build against it.*

### 4.1 Docker-in-Docker is disabled → baselines can't be sibling containers

- **Symptom.** The approved L4 design ran vLLM/SGLang/TRT-LLM as sibling
  containers via the host Docker socket (`docker run --gpus all`). On vast.ai
  there's no Docker daemon in the onstart container and no way to get one.
- **Root cause.** vast.ai disables Docker-in-Docker "for security." The
  create-instance API exposes only `-e`/`-h`/`-p` — no `--privileged`, no
  `-v /var/run/docker.sock`. The sibling-container approach is *structurally
  impossible*, not just hard.
- **Fix.** Pivot A: pip-install vLLM + SGLang into isolated venvs and run them as
  **background processes** sharing the GPU with smid (`afcdd1d`). `smid bench`
  grew a `Process` `LaunchSpec` alongside the existing `Docker` one. TRT-LLM
  (not pip-installable) deferred.
- **Lesson.** Confirm the platform supports your integration *primitive* before
  building on it. The pivot was cheap because the harness already abstracted
  "launch a baseline" — but the design assumed a capability the platform denies.

---

## Cluster 5 — Footguns in your own harness

> **Reusable as:** a post on the traps you build for yourself. The theme: *the
> sharpest edges are the ones that look like features.*

### 5.1 `presign --fetch` deletes the object it downloads

- **Symptom.** Reading a run's `report.md`/`telemetry.json` with `smid storage
  presign --fetch` **deleted them from B2**. Lost the run-`774f90a4` artifacts to
  a read-only-intent command.
- **Root cause.** `--fetch` is a consume-and-delete workflow (download, then
  "key cleaned up"). Using it to *read* silently destroys.
- **Fix.** Procedure: plain `presign` (GET URL) + `curl` to read; reserve
  `--fetch` for genuine consume workflows.
- **Lesson.** A destructive default on a verb that reads like "get" is a trap.
  Name consume-and-delete operations so they can't be mistaken for reads.

### 5.2 The tile-DB that looks like the throughput lever but is dead

- **Symptom.** The autotune tile-shape DB + `cublaslt::select_backend` /
  `MatmulBackend::CublasLt` *read* like the matmul throughput path. The instinct,
  facing the L4 perf bar, is to add Qwen-shaped tile entries.
- **Root cause** (verified in live code). `tile_db.lookup` runs at compile but
  only feeds a `tracing::info!` line — the returned config is never passed to the
  emitter. The runtime `KernelEntry` enum has only `Cuda`/`Cpu`/`Stub` — **no
  `CublasLt` variant** — and `select_backend`/`MatmulBackend::CublasLt` have *zero*
  runtime references. The whole path is telemetry-only; the runtime JIT emits
  the live BF16-weight warp-GEMV decode kernel (eight output warps sharing one
  activation tile) and the optional WMMA `_tc` companion.
- **Fix.** None needed — the lesson is *don't* "fix" it. Adding tile entries
  would flip a log line from "0/N matched" to "N/N matched" and change nothing
  that runs.
- **Lesson.** Code that's named like a hot path isn't necessarily *wired into*
  one. Before optimizing a subsystem, confirm it has a live call site at runtime —
  grep for where its output is *consumed*, not just produced. (See also the
  companion finding: the AOT-compiled cubin embedded in the `.smid` is never
  loaded — the runtime re-JITs from the IR. Two compile paths that look like one.)

### 5.3 The L4 onstart that was a silent stub

- **Symptom.** An approved L4 run provisioned an H100, the box exited almost
  instantly, and the orchestrator polled a dead box for 1500s — $1.85 across 2
  jobs, **zero capture**.
- **Root cause.** `orchestrate_onstart_script` handled `L0|L1|L2|L3` explicitly;
  the catch-all `other =>` arm (which caught `L4`) returned a bare `echo
  "unsupported"; exit 2` — no fail_capture trap, no awscli, no `.OK`/`.FAIL`, no
  binary fetch. And a `max_wait: ...min(1500)` clamp would have killed even a
  working L4 box (which needs up to 7200s). `--dry-run` doesn't catch this — it
  validates the job matrix, not that a layer has an onstart handler.
- **Fix** (`af3c16d`). Wire the L4 arm into the match (reusing the existing
  trap); drop the unsafe poll clamp; make `smid bench` fail-hard if no real
  baseline comes up (no synthetic "Success").
- **Lesson.** A catch-all branch that silently degrades is worse than a loud
  failure: it spends real money producing nothing diagnosable. Make the
  unhandled case **fail loudly with capture**, and don't trust a dry-run to
  exercise a code path it doesn't reach.

---

## The patterns underneath

Across all five clusters, the same few principles recur — they're the real
takeaways:

1. **The capture has to lead the work.** Every diagnosis came from evidence the
   box shipped out *before* it died. Instrumentation placed after the risky step,
   or a failure path that doesn't upload the relevant log, yields a blind hang.
   (2.1, 2.3, 3.x)
2. **Half-success is the expensive failure mode.** The cloud API allocates but
   reports failure (1.1); the box boots a contract but not an instance (1.2); the
   stub exits cleanly having done nothing (5.3). Loud total failure is cheap;
   quiet partial success is what bleeds dollars.
3. **A pinned package is not a pinned environment.** Transitive deps and model
   config formats drift independently of the version you pinned. (3.1, 3.2, 3.3)
4. **Confirm the call site, not the name.** Code named like a hot path, a verb
   named like a read, a layer that looks handled — verify what actually runs.
   (5.1, 5.2, 5.3)
5. **Idempotency turns a restart from a disaster into a no-op.** The single
   highest-leverage robustness fix was making the 15 GB fetch skippable. (2.3)

---

## See also

- [autonomous-loop.md](autonomous-loop.md) — the loop these failures were hit
  inside; §5 bright lines encode several of these lessons as hard rules.
- [dev-loop-automation.md](dev-loop-automation.md) — the decide-vs-ask matrix and
  resumability model; the orphan-reaper and presign lessons live there as AUTO vs
  GATE distinctions.
- [progress-analysis.md](progress-analysis.md) — where these failures sit on the
  research↔progress map; the tile-DB finding (5.2) is load-bearing for the L4
  thesis status.
- [../../progress/runs/](../../progress/runs/) — the raw run ledger with the real
  spends and failure-reason text quoted above.
