# vast.ai Workflow

vast.ai is the GPU lane substrate. It is the cheapest reliable source of CUDA spot capacity, with an open API and a deep marketplace. Smid drives it through the **orchestrator** (`crates/smid-orchestrate`), which combines campaign planning, cost ceilings, dedup, heartbeats, and never-delete-volume guarantees.

This doc covers what's implemented today, how the orchestrator interacts with vast.ai, how persistent storage is handled, and where the integration lives in code.

## The orchestrator-driven flow

```
┌─ campaign.yaml ───────────────────────────────────────────────────────────┐
│ name: nightly                                                              │
│ models:   [ "meta-llama/Llama-3.1-8B-Instruct" ]                          │
│ gpus:     [ "h100-sxm-80gb" ]                                             │
│ workloads:[ "chat-mixed" ]                                                │
│ layers:   [ "L0", "L1", "L2" ]                                            │
│ component_tags: [ "kernel:matmul-const-folded" ]                          │
│ max_cost_per_job_usd:    1.0    # hard ceiling                            │
│ max_cost_per_session_usd: 20.0  # hard ceiling                            │
│ idle_timeout_s:           300                                              │
│ allow_on_demand:         false  # spot-only                                │
│ region:                  fsn1   # Hetzner object store                    │
└──────────────────────────────────────────────────────────────────────────┘
                                    │
                            smid orchestrate
                                    │
                                    ▼
┌─ Orchestrator (Orchestrator::run_job, one job at a time) ─────────────────┐
│ 1. dedup + gate preflight ──► accepted hit → JobOutcome::DedupHit         │
│                                                  (no instance provisioned) │
│ 2. session ceiling check  ──► breach → JobOutcome::CostCeilingTripped     │
│ 3. provider.provision()                                                    │
│ 4. heartbeat write + 30-s background refresher                             │
│ 5. JobRunner.run(progress.tick())  ─── bench loop on the instance         │
│ 6. provider.terminate_instance()   ─── VOLUME NEVER TOUCHED               │
│ 7. heartbeat clear + telemetry + accepted-result dedup marker write       │
└──────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                            Hetzner Object Storage
                            (runs/, dedup/, heartbeats/, …)
```

Two things to internalise:

1. **The orchestrator only ever calls `terminate_instance`. There is no `delete_volume` method on the `Provider` trait.** The vast.ai volume — where we pay for `/persistent` storage — survives every job.
2. **Every cost ceiling is checked from inside `smid-orchestrate`.** They cannot be bypassed by a CLI flag. If a `VastAiProvider` impl ever tries to provision above the rate cap, the orchestrator aborts before the instance starts.

## Volume layout convention

The instance mounts the vast.ai persistent volume at `/workspace` (configurable). The orchestrator's `VolumeLayout` enforces this split:

```
/workspace/
├── persistent/      ← never auto-deleted by smid
│   ├── hf_cache/    ← HuggingFace weights (re-use across jobs)
│   ├── toolkit/     ← CUDA toolkit, pinned env, etc.
│   └── smid_cache/  ← compiled smid artefacts cached across runs
└── scratch/         ← per-run temp; wiped on instance teardown
    └── <run_id>/    ← made unique per `Orchestrator::run_job` call
```

`VolumeLayout::protected_paths()` is the canonical "never recursively delete" list. `ScratchDir::check_safe_to_delete()` refuses to act on any path overlapping that list — typo defence for the future `smid storage gc --confirm` command.

After every instance termination, the instance-side bootstrap runs `smid storage volume-inventory --volume-id <id> --instance-id <id>` (see `crates/smid-orchestrate/src/inventory.rs`), which uploads `inventory/<volume_id>/<unix_ts>.json` to Hetzner. Two consecutive inventories should agree on `/persistent` contents; a diff is a paid-storage leak to investigate.

## Heartbeats and orphan reaper

While a job runs, the orchestrator's background task refreshes `heartbeats/<instance_id>.json` every 30 s. On clean teardown the heartbeat is removed.

At orchestrator start-up, the orphan detector lists `heartbeats/` and treats any record older than `--orphan-after-s` (default 120 s) as an instance left running by a crashed earlier orchestrator. Code paths exist; the operator runs:

```
$ smid storage heartbeats --orphan-after-s 120 --orphans-only
2 orphan heartbeat record(s) (orphan-after=120s):
  instance=vast-7  run=r42  gpu=h100  $2.40/h  age=940s  campaign=nightly
  instance=vast-8  run=r43  gpu=h100  $2.40/h  age=860s  campaign=nightly
```

The operator then terminates those instances via the upcoming reaper command (or, today, the vast.ai dashboard). The volume stays.

## Cost guardrails (the hard ones)

These are enforced in code, not in docs:

| Guardrail | Where it lives | Default |
|---|---|---|
| Per-job dollar ceiling | `SpendTracker::check` → `CeilingDecision::AbortJob` | $1.00 |
| Per-session dollar ceiling | same → `AbortSession` | $20.00 |
| Idle timeout | `IdleWatchdog::is_idle_too_long` | 300 s |
| Wall-clock cap per job | `CampaignJob.max_wall_s` (capped further by `TestLayer::wall_s()`) | 30 min, smaller for L0/L1 |
| Spot only | `CampaignJob.allow_on_demand` default `false` | spot only |
| Offline plan | `smid orchestrate --dry-run` | no credentials or API calls |
| Read-only live gate | `smid orchestrate --preflight` | artifacts, active instances, volumes, offers, projected spend |
| Explicit spend confirmation | `smid orchestrate --confirm-spend` | required for provisioning |
| Benchmark acceptance | `quality_gates.<workload>` | optional; every configured metric must pass |

The live Vast provider is wired. An invocation without `--confirm-spend`
returns after printing the plan, and `--preflight` conflicts with
`--confirm-spend` at argument parsing, so a read-only readiness check cannot
accidentally become a rental.

L4 campaigns should encode their release criteria rather than relying on an
operator to interpret a Markdown report:

```yaml
workloads: ["chat-mixed", "long-context-decode"]
quality_gates:
  chat-mixed:
    min_mmlu: 50.0
    min_speedup_vs_baseline: 1.7
    max_mmlu_drop_from_exact: 0.1
  long-context-decode:
    min_mmlu: 50.0
    min_speedup_vs_baseline: 2.0
    max_mmlu_drop_from_exact: 0.1
```

The host evaluates these thresholds against the structured benchmark JSON. A
remote `.OK` proves that the benchmark completed; it does not override a missed
quality or performance bar. Failed measurements retain their real telemetry
and never create a dedup-success marker. Dedup identity is derived from the
content-addressed binary plus the model artifact, workload, layer, container,
runtime environment, GPU, and pinned git SHA—not from a fresh run id.
Changing only a gate re-evaluates cached telemetry without renting another GPU.
For L4, `min_mmlu` is also passed to `smid bench --min-smid-mmlu`: Smid is
measured first, and a failed server, invalid metrics, or missed absolute floor
aborts before baseline processes launch. Relative quality and performance bars
still run after the primary baseline is measured.

Model-specific optimization lanes can add
`SMID_REQUIRE_FUSED_MATMUL_ELEMENTWISE=1` and/or
`SMID_REQUIRE_FUSED_MATMUL_BIAS=1` to `runtime_env`. Before measurement, the
benchmark then requires `/health` to report at least one matching compiled
weighted fusion group. After measurement—and still before any baseline
starts—it requires every corresponding successful-launch counter to have
advanced. Missing, malformed, zero, or stalled telemetry fails the job closed.
Use the Elementwise contract for gated-MLP families such as
Llama/Mistral/Gemma and the Bias contract where learned projection biases are
expected; the runtime environment is part of the dedup identity.

Real-model campaigns can also set `SMID_MAX_HOST_WEIGHT_BYTES` to a positive
integer. After the CUDA engine is ready and before measurement, the benchmark
requires `/health.host_weight_bytes` to exist, be an unsigned integer, and not
exceed that ceiling. This catches regressions that upload projection weights to
the GPU but accidentally retain their full F32 host copies. For
Qwen2.5-7B-Instruct, the required F32 embedding table alone is 2,179,989,504
bytes, so use a ceiling above that irreducible floor rather than expecting zero
host-weight residency. The runtime environment remains part of the dedup
identity.

Decode-kernel A/B campaigns may add `SMID_PACKED_BF16_GEMV=1`. This selects the
pair-loaded companion only for positive, even K widths; odd widths retain the
scalar kernel and the flag-off path is unchanged. Because the packed kernel
changes lane assignment and F32 reduction order, promotion requires strict L1
numerical agreement plus L4 latency/throughput evidence on both an Ada SKU
(L4) and Hopper (H100). Keep the flag out of production campaign defaults until
those gates pass; `runtime_env` already makes the A/B lanes distinct dedup
identities.

## REST API surface (provider impl target)

The vast.ai REST base is `https://console.vast.ai/api/v0/`. Auth via `Authorization: Bearer <API_KEY>` or `?api_key=`.

| Purpose | Method | Path |
|---|---|---|
| Search marketplace offers | `POST` | `/bundles/` (body = JSON query) |
| Create instance from offer | `PUT` | `/asks/{id}/` |
| List my instances | `GET` | `/instances/` |
| Stop instance | `PUT` | `/instances/{id}/` (`{"state":"stopped"}`) |
| Destroy instance | `DELETE` | `/instances/{id}/` |
| Show machine logs | `GET` | `/instances/request_logs/{id}/` |
| Set bid price | `PUT` | `/instances/bid_price/{id}/` |

The trait the orchestrator expects:

```rust
pub trait Provider: Send + Sync {
    async fn provision(&self, req: ProvisionRequest) -> Result<ProvisionedInstance>;
    async fn terminate_instance(&self, instance_id: &str) -> Result<()>;   // never deletes volume
    async fn check_preempted(&self, instance_id: &str) -> Result<bool>;
}
```

These methods are implemented by the CLI's Vast provider. Read-only preflight
reuses the exact same marketplace-query builder as `provision`, preventing the
displayed capacity and price from drifting away from the live rental path.

## The instance bootstrap (`onstart.sh`)

The vast.ai bootstrap script is the only thing the orchestrator can't model in Rust — vast.ai requires a shell string in the create-instance call. The orchestrator generates it per-job from a `JobContext` populated in the `RunCoordinator` before each `Orchestrator::run_job`. Source of truth: [`crates/smid-cli/src/main.rs::orchestrate_onstart_script`](../../crates/smid-cli/src/main.rs).

The live shape is:

```bash
#!/bin/bash
mkdir -p /var/log
exec > >(tee -a /var/log/smid-onstart.log) 2>&1
set -uo pipefail

# Env the smid binary needs for its --upload-on-failure path.
export AWS_ACCESS_KEY_ID="…"  AWS_SECRET_ACCESS_KEY="…"  AWS_DEFAULT_REGION="…"
export S3_ENDPOINT="…"  S3_BUCKET="…"  S3_REGION="…"
export SMID_RUN_ID="$RUN_ID"  SMID_CAMPAIGN="…"  SMID_LAYER="L0|L1"

# fail_capture: on any non-zero exit, upload onstart.log to
# runs/<run_id>/logs/ and write the FAIL marker. The host runner
# polls both OK and FAIL keys and surfaces the log tail in
# JobReport::failure_reason.
fail_capture() {
  local rc=$?
  aws ... s3 cp /var/log/smid-onstart.log s3://$S3_BUCKET/runs/$SMID_RUN_ID/logs/onstart.log || true
  echo "rc=$rc" | aws ... s3 cp - s3://$S3_BUCKET/$FAIL_KEY || true
  exit "$rc"
}
trap fail_capture ERR

# Tooling: awscli (for log uploads) + curl (for binary fetch).
apt-get update -qq && apt-get install -y -qq --no-install-recommends curl python3-pip
pip install --quiet --no-cache-dir awscli

# Fetch the smid binary from a presigned URL (~30min TTL) — no
# long-lived creds touch the box for the artifact pull itself.
curl -fsSL "$SMID_BINARY_URL" -o /usr/local/bin/smid
chmod +x /usr/local/bin/smid

# Per-layer command. L1 uses --upload-on-failure so a kernel
# divergence drops a FailureCapture + KernelDiffReport + Reproducer
# into runs/<run_id>/ before the trap fires.
case "$SMID_LAYER" in
  L0) /usr/local/bin/smid component-tests smoke ;;
  L1) /usr/local/bin/smid component-tests kernels --upload-on-failure --run-id "$SMID_RUN_ID" ;;
esac

# Success → OK marker. Host runner detects this and ends the poll loop.
echo "ok $(date -u +%FT%TZ)" | aws ... s3 cp - s3://$S3_BUCKET/$OK_KEY
```

A few things deliberately *not* in the live script today:
- No `/workspace/persistent/...` mkdir — the wire-up phase uses `volume_id: None`. Persistent-volume caching for hf_cache / smid_cache lands when image-pull cost becomes the iteration-loop bottleneck.
- No `smid bench` invocation — that's L3/L4 (vLLM/SGLang/TRT-LLM baselines) and lives in a later chunk.
- No backstop `sleep && shutdown -h now` — vast.ai's contract terminates on exit; the host-side `idle_timeout_s` and `max_wall_s` ceilings catch the bad cases.

The orchestrator on the host side handles cost accounting, heartbeat, and termination; this script only handles "what to run on the box once it boots".

## Paired GPU confidence batch

`campaigns/megakernel-confidence.yaml` expands to one H100 job and one L4 job.
Each provision runs the complete L1 kernel suite, the L2 real-family graph
suite, and four alternating paired comparisons:

- split QKV/RoPE-attention versus the full decode megakernel across six major
  model-family topologies at batch 1 and continuous-batch sizes 2/4/8/16/32;
- exact BF16 prefill K=16 versus K=32 over attention and MLP shapes;
- scalar versus pair-loaded BF16 decode GEMV over standalone attention/MLP,
  fused-SiLU MLP, and fused-GQA QKV topologies;
- full-logits greedy prefill versus indexed terminal-row ArgMax.

```bash
smid component-tests confidence \
  --run-id "$SMID_RUN_ID" \
  --upload \
  --output /tmp/smid-confidence.json
```

The uploaded `runs/<run_id>/confidence.json` records every timing sample,
numerical A/B error, launch-counter delta, shape, and device-to-host byte
contract. The control decode arm must execute exactly two fused launches per
token (QKV followed by RoPE-attention); the experimental arm must execute
exactly one full decode launch. K=16 and K=32 prefill outputs must be bit exact,
packed GEMV must remain within its per-output F32 tolerance, and indexed
prefill must return the same request tokens as full logits. Any deviation fails
the confidence command.

After the jobs finish, aggregate the newest evidence and fail closed unless
both architectures meet the paired speedup gate:

```bash
smid telemetry confidence \
  --campaign megakernel-confidence \
  --require-sku h100-sxm-80gb \
  --require-sku l4-24gb \
  --min-speedup 1.03 \
  --policy-output /etc/smid/runtime-policy.json \
  --enforce
```

The reader rejects failed L1/L2 suites, numerical mismatches, invalid launch
contracts, and inconsistent transfer-byte claims. Fewer than five pairs or
relative median absolute deviation above 10% yields `collect-more`. K=32 is
recommended only when every measured shape clears the speedup threshold; one
shape regression retains K=16. Packed GEMV follows the same every-shape rule
and remains scalar if either projection class regresses. Decode decisions are
retained independently for every GPU SKU, model-family topology, and batch
size, so a slow cell cannot hide a win or disable another valid tier.
`--policy-output` writes `smid.runtime-policy.v1` with the exact run/source SHA,
decision, paired median, relative MAD, and reason for every cell. Set
`SMID_RUNTIME_POLICY` to that file and `SMID_GPU_SKU` to the active campaign SKU
to enable only candidates carrying an explicit `enable`: per-topology/batch
decode megakernels, exact-prefill K=32, packed BF16 GEMV, and indexed greedy
prefill. Missing, rejected, or unknown evidence fails closed to the established
candidate-specific baseline. `SMID_FUSED_DECODE_MEGAKERNEL=0|1`,
`SMID_BF16_GEMM_K_TILE=16|32`, `SMID_PACKED_BF16_GEMV=0|1`, and
`SMID_INDEXED_GREEDY_PREFILL=0|1` explicitly override the artifact for
deterministic A/B diagnostics. `--enforce` requires all non-batched candidates
on every required SKU and rejects incomplete/noisy batched evidence while
allowing valid per-cell keep-baseline decisions.

## Pricing and bid strategy

- **Spot:** clearing-price bid, typically 50–70% under on-demand. The campaign defaults to spot-only.
- **On-demand fallback:** opt-in per campaign (`allow_on_demand: true`). After N spot preemptions on the same job, we may add an automatic fallback policy — out of scope today.
- **Bid 1.3–1.5× the floor** to minimise evictions while still capturing the spot discount; the provider impl sets this when it picks an offer.
- **Filter on `reliability ≥ 0.95`** in the offer search; low-reliability hosts evict often and waste your image pull.

## Default lane = H100 SXM 80 GB spot

Phase 1's exit-criteria workloads are H100 / H200. The default test lane stays H100 spot at ~$1.50–$2.50/hr; H200 only when we need the larger HBM. A100 remains useful for cheap functional verification (L0/L1 component tests) where the SM_90-specific features aren't being exercised.

## Failure modes

| Mode | What the orchestrator does |
|---|---|
| Spot preemption mid-test | `provider.check_preempted()` returns true → `JobOutcome::Preempted`; the next dedup-aware re-run picks it up. |
| Image pull stalls | `onstart.sh` wall-clock backstop kills the box; orphan detector cleans the heartbeat next start. |
| vast.ai API hiccup | `Provider` impl wraps `reqwest` with exponential-backoff retries. |
| Webhook doesn't fire | The orchestrator does not depend on a webhook. Heartbeats are pull-based; the orphan detector handles the residual case. |
| Cost ceiling about to trip | `CeilingDecision::AbortJob` → orchestrator terminates the instance, marks `CostCeilingTripped` in telemetry, moves to the next job. |
| Idle watchdog fires | Instance terminated, marked `IdleTimeout`. Volume preserved. |

## See also

- [autonomous-loop.md](autonomous-loop.md) — full agent playbook (this is the day-to-day reference).
- [object-storage.md](object-storage.md) — Hetzner key layout for every record this flow produces.
- [cost-model.md](cost-model.md) — `$/successful-test` math.
- [../adr/0005-vastai-r2-for-gpu-ci.md](../adr/0005-vastai-r2-for-gpu-ci.md) — why vast.ai over the alternatives. (Storage substrate moved to Hetzner in 2026-05.)
- [`crates/smid-orchestrate/src/orchestrator.rs`](../../crates/smid-orchestrate/src/orchestrator.rs) — the state machine.
- [`crates/smid-orchestrate/src/provider.rs`](../../crates/smid-orchestrate/src/provider.rs) — the trait + stub.
