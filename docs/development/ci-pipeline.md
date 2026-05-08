# CI Pipeline

The unified picture of how a test or benchmark run gets from a developer's laptop to a result blob in R2.

## High-level flow

```
┌────────────────────────────────────────────────────────────────┐
│ 1. Developer / GHA runner                                       │
│   - cargo build inside builder image                            │
│   - zstd -19 + blake3 the artifact                              │
│   - upload to R2: smid-artifacts/<sha>/<target>/runner.tar.zst  │
│   - enqueue test job in dispatcher                              │
└────────────────────────────────────────────────────────────────┘
                          ↓
┌────────────────────────────────────────────────────────────────┐
│ 2. Dispatcher                                                   │
│   - Pulls jobs from sled-backed queue                           │
│   - For each job, picks cheapest Provider that satisfies the    │
│     job's SKU constraint:                                       │
│        VastAiProvider     → GPU spot                             │
│        AwsSpotProvider    → CPU spot (primary CPU lane)          │
│        LatitudeProvider   → CPU bare metal (when needed)         │
│   - Provisions the instance with onstart.sh injecting R2 URL    │
│     + queue endpoint + callback URL                             │
└────────────────────────────────────────────────────────────────┘
                          ↓
┌────────────────────────────────────────────────────────────────┐
│ 3. Rented instance (per-SKU)                                    │
│   - Boots from slim image                                       │
│   - onstart.sh:                                                 │
│       a. detect-sku.sh → canonical SKU string                   │
│       b. curl presigned R2 URL → /workspace                     │
│       c. /workspace/run.sh                                      │
│       d. POST result to dispatcher webhook                      │
│       e. shutdown -h now                                        │
└────────────────────────────────────────────────────────────────┘
                          ↓
┌────────────────────────────────────────────────────────────────┐
│ 4. Dispatcher (cont.)                                            │
│   - Receives webhook                                             │
│   - Records result blob URL + cost telemetry                     │
│   - Calls Provider::terminate                                    │
│   - Updates dashboard                                            │
└────────────────────────────────────────────────────────────────┘
```

## The `Provider` trait

```rust
// Illustrative — actual definition lands in Phase 0 Lane D.
pub trait Provider: Send + Sync {
    /// Return the offers (price + SKU pairs) currently available.
    async fn list_offers(&self, filter: &OfferFilter) -> Result<Vec<Offer>>;

    /// Provision a box. Returns a handle once provisioning has *started*;
    /// the box may not be fully booted yet.
    async fn provision(&self, offer: &Offer, params: &ProvisionParams) -> Result<BoxHandle>;

    /// Tear down a box. Idempotent.
    async fn terminate(&self, handle: &BoxHandle) -> Result<()>;

    /// Stream logs for debug.
    async fn logs(&self, handle: &BoxHandle) -> Result<impl AsyncRead>;

    /// Some providers are *persistent* (Hetzner monthly), most aren't.
    fn is_persistent(&self) -> bool;
}

pub struct ProvisionParams {
    pub image: String,                    // docker image URI
    pub onstart: String,                  // shell script to run on first boot
    pub env: BTreeMap<String, String>,    // env vars (R2 creds, callback URL, build SHA)
    pub disk_gb: u32,
    pub max_lifetime: Duration,
    pub bid_strategy: BidStrategy,
}
```

`VastAiProvider` (GPU spot) is implemented in Phase 0 Lane D. `AwsSpotProvider` and `LatitudeProvider` are added in Phase 3 (when CPU coverage broadens).

## Job lifecycle

```text
JobState:
    enqueued       → entered the dispatcher queue
    matched        → matched to an offer
    provisioning   → instance creating
    running        → instance booted, agent running, work in progress
    completed      → success webhook received
    failed         → failure webhook OR timeout OR provider error
    abandoned      → stale, dispatcher gave up
```

Each transition is logged with timestamp + cost-so-far, written to the dispatcher's Postgres-backed accounting table.

## Saturation invariant

A rented vast.ai instance is either (a) running, (b) fetching the next job (≤60s), or (c) being torn down. Idle > 60s while the queue is non-empty is a *control-plane bug*, not a fact of life. The dispatcher panics in dev and alarms in prod.

This is not symmetric: the queue *can* be empty (no jobs to do); when it is, idle instances tear down on their idle-timeout. The bug is "queue non-empty AND instances idle." That should never happen.

For long-lived providers (T1 Hetzner, if we ever revive that lane), the saturation alarm is more subtle: a 7-day idle ratio > 50% triggers a "consider downgrading to spot" warning.

## Build pipeline

The artifact uploaded to R2 is what the rented box runs. Concrete shape:

```
runner.tar.zst                          # zstd -19 archive
├── smid-runner                          # Rust binary, the agent
├── module.smid                          # the compiled Smid binary under test
├── tests/                               # test harness scripts
│   ├── smoke.sh
│   ├── benchmarks/
│   │   ├── chat-mixed.yaml
│   │   ├── long-context-decode.yaml
│   │   └── ...
│   └── quality/
│       ├── mmlu-256.yaml
│       └── ...
└── manifest.json                        # what's in here, hashes, build timestamp
```

The `smid-runner` agent on the box reads the job from the dispatcher's queue, decides what to run from `tests/`, executes, posts results.

## CI from a PR

GitHub Actions workflow on PR push:

1. `cargo nextest run --workspace` (CPU-only smoke; ~3 min).
2. If passing, `cargo build --release --target x86_64-unknown-linux-gnu` inside the builder Docker image (~5 min).
3. `tar -cf - target/release/smid-runner ./module.smid ./tests/ | zstd -19 -o runner.tar.zst`.
4. Upload to R2: `s3://smid-artifacts/${GITHUB_SHA}/x86_64-cuda12.6-h100/runner.tar.zst`.
5. POST job spec to dispatcher: `{ "sha": "...", "target": "h100-sxm-80gb", "test_set": "smoke" }`.
6. Dispatcher provisions, runs, replies via webhook to GitHub Actions check.
7. PR check goes green / red based on smoke result.
8. Cost telemetry: `$/successful-test` for this PR appended to the per-PR cost table.

For benchmark-day runs, step 5 swaps to `{ "test_set": "full-bench-grid" }`, which fans out across multiple SKUs.

## Per-PR cost cap

Hard cap: each PR can spend at most $50 in CI cost (≈ 100 H100-hours of typical work). If the cap is hit, fan-out throttles to single-SKU smoke; release-candidate fan-out requires explicit approval.

## What this pipeline doesn't do

- **Run quality evals on every PR.** Only smoke + 256-prompt MMLU subset. Full evals run nightly + on release candidates.
- **Pre-commit GitHub Actions on docs-only changes.** Skipped via path filter.
- **Cross-target compilation per PR.** A PR touching Rust code only triggers the relevant target's CI; a PR touching the algorithm library triggers all targets.

## Failure recovery

- **Spot interruption:** webhook-with-failure → dispatcher re-queues onto a fresh on-demand instance.
- **Network failure:** dispatcher polls instance state every 30 s; if instance is gone and we never got a webhook, mark as failed and retry once.
- **Hung runner:** belt-and-suspenders timeout in `onstart.sh` (`( sleep 1800 && shutdown -h now ) &`) plus dispatcher-side timeout cap.
- **Bad image / pull failure:** detected at boot; dispatcher rolls back to the previous known-good image.
- **R2 unavailable:** rare; we fail fast and let GitHub Actions retry the whole pipeline.

## See also

- [vastai-workflow.md](vastai-workflow.md) — `VastAiProvider` details.
- [cpu-dev.md](cpu-dev.md) — `AwsSpotProvider` / `LatitudeProvider` details.
- [object-storage.md](object-storage.md) — R2 layout.
- [cost-model.md](cost-model.md) — `$/successful-test` math.
- [../adr/0011-multi-provider-ci.md](../adr/0011-multi-provider-ci.md) — design rationale.
