# Cost Model

The lead metric for CI is **`$/successful-test`** for the GPU lane and **variable-only `$-spend`** for the CPU lane. Both are tracked daily and visible on the engineering dashboard. Anything that reduces the numerator without reducing the denominator is funded.

## GPU lane: `$/successful-test`

`$/successful-test` = (vast.ai + R2 spend over period) / (successful test runs over period).

Tracked per PR, per day, per week. Stored in a Postgres table keyed by `(git_sha, gpu_class, attempt)`.

Why "successful": failed tests still cost money, but charging only against successes makes the metric honest about real throughput. A pipeline with 50% failure rate has effectively 2× $/successful-test even if every test costs the same.

## CPU lane: variable-only $-spend

For Phase 0/1/2, the CPU lane is hourly cloud only. We don't have a $/successful-test figure because there's no fixed cost to amortise over successes — every test is its own line item. We track:

- **$-spend per day**, per SKU class.
- **Tests run / successful per day** (denominator parity with GPU).
- **Per-test wall time** (slower SKUs cost more in time even at the same $/hr).

If at any point the CPU run-volume crosses ~150 test-hours/SKU/month sustained, we revisit and consider an always-hot Hetzner monthly box. Math in [cpu-dev.md](cpu-dev.md).

## The saturation invariant

> A rented vast.ai instance is either (a) running a test, (b) fetching the next job from the queue (≤60 s), or (c) being torn down. Idle > 60 s on a rented instance is a *control-plane bug*, not a fact of life.

The dispatcher panics in dev and alarms in prod when the invariant is violated. This is the operational expression of the principle: GPUs and CPUs are not allowed to be idle while jobs are queued.

Concretely, the dispatcher's hot loop is:

```rust
loop {
    let q       = queue.depth();
    let active  = instances.iter().filter(|i| i.busy()).count();
    let idle    = instances.iter().filter(|i| i.idle_secs() > timeout(i.sku)).collect::<Vec<_>>();

    if q > 0 && active < instances.len() {
        dispatch_next();
    }
    if q > 0 && active == instances.len() && budget_allows() {
        spawn_one();
    }
    for i in idle {
        destroy(i);
    }

    // Saturation invariant — alarm if violated for > 5 min sustained.
    metrics::counter!("dispatcher.saturation_violation").increment(
        if q == 0 || active == instances.len() { 0 } else { 1 }
    );

    sleep(POLL_INTERVAL);
}
```

## Cost-minimisation tactics (GPU)

1. **A100 40 GB spot is the default lane.** $0.30/hr × 5-min test = $0.025/test. Escalate to H100 PCIe spot only for SM_90 features (FP8 tensor cores, TMA, distributed shared memory). B200 escalation only when FP4 codegen needs it; default to on-demand because spot inventory is thin until mid-2026.
2. **Bundle-the-batch.** Queue is sorted to maximise artifact locality: jobs sharing a `git_sha` artifact are scheduled contiguously so the artifact stays in `/workspace`'s page cache.
3. **CPU feeds GPU.** Builds, analysis-bundle generation, calibration runs that don't *need* a GPU happen on the dispatcher box (or GHA runner). The GPU instance only ever runs the parts that need a GPU.
4. **Spot/interruptible by default; on-demand only for hard-deadline jobs** (release builds, benchmark days).
5. **Idle-timeout teardown.** 5-min window on cheap SKUs (A100/L40S), 2-min on expensive (H100/H200/B200). The hard `( sleep 1800 && shutdown -h now ) &` belt-and-suspenders defends against runner hangs.
6. **Per-PR fan-out cap.** A PR can fan out across at most M concurrent instances. M = 4 is the default; release-candidate work raises it to 16.
7. **Free egress via R2.** $0 egress on Cloudflare R2 is decisive for our pull patterns; see [object-storage.md](object-storage.md).
8. **No native vast.ai webhook → onstart-script POST.** Runner POSTs success/failure to dispatcher webhook, then `shutdown -h now`; dispatcher reaps via `DELETE /instances/{id}/`.

## Cost-minimisation tactics (CPU)

1. **AWS spot is primary.** Cheapest, broadest SKU coverage. Indicative spot prices below.
2. **Latitude.sh hourly bare metal only when needed** — for MRDIMM, full PMU, multi-socket NUMA tests.
3. **Per-PR fan-out cap.** Cap CPU fan-out at 8 concurrent instances per PR.
4. **AWS Budgets alarm at $500/month** for the CPU lane. Hard cap, not soft warning.
5. **No always-hot infrastructure** until empirical run-volume justifies it.

## Indicative pricing (May 2026)

### GPU spot on vast.ai

| SKU | Spot $/hr (typical) | Notes |
|---|---|---|
| A100 40GB | $0.30–$0.40 | **Default lane** |
| A100 80GB | $0.40–$0.70 | Plentiful |
| H100 PCIe | $0.70–$1.20 | SM_90 escalation |
| H100 SXM | $1.20–$1.50 | NVLink-needed escalation |
| L40S | $0.40–$0.60 | Demos for compute-rich/BW-poor regime |
| H200 SXM | $1.40–$2.20 | When 141 GB matters |
| B200 | $2.50–$4.50 (on-demand often $5–$8) | Phase 4+ |

### CPU spot on AWS

| SKU | Spot $/hr (typical) |
|---|---|
| `c8i.4xlarge` (Granite Rapids) | $0.18–$0.22 |
| `c7i.4xlarge` (Sapphire Rapids) | $0.15–$0.18 |
| `c8a.4xlarge` (Turin) | $0.13–$0.16 |
| `c7a.4xlarge` (Bergamo / Genoa) | $0.12–$0.14 |
| `c8g.4xlarge` (Graviton 4) | $0.08–$0.10 |
| `c7g.4xlarge` (Graviton 3) | $0.05–$0.08 |
| `c8i.metal-48xl` (full Granite, 96c) | $2.50–$3.50 |

## Budget envelope (steady state)

For Phase 0/1/2 (months 1–9), expected monthly CI spend:

| Bucket | Budget | Notes |
|---|---|---|
| GPU lane (vast.ai spot) | $500–$1,500/mo | Scales with PR rate; bench-day spikes; cap at $2,000/mo via vast.ai budget alarm |
| CPU lane (AWS spot routine) | $50–$200/mo | Routine kernel benchmarks |
| CPU lane (AWS bare-metal-when-needed) | $20–$50/mo | MRDIMM / PMU / NUMA tests |
| CPU lane (Latitude.sh occasional) | up to $100/mo | Exotic SKUs |
| R2 storage + ops | ~$30–$50/mo | A few TB, modest op rate |
| Postgres + dispatcher VM | ~$20/mo | $5/mo VM + cheap managed Postgres |
| **Total CI** | **~$700–$2,000/mo** | Sized for moderate PR throughput |

Phase 3+ adds the CPU SKU sweep: budget grows to ~$3,000/mo as we run regular comparisons across all CPU backends.

## Dashboard

A Grafana dashboard fronts Prometheus metrics from the dispatcher:

- Per-day `$/successful-test` (GPU).
- Per-day total `$-spend` (GPU + CPU split).
- Per-PR cost-spent today.
- Saturation violation rate (should be near zero).
- Test-success rate (should be > 95% steady-state; spikes indicate flaky tests).
- Image-pull cold/hot ratio (informs hot-pool decisions).

The dashboard is the operational gate. We look at it at the start of each weekly CI review.

## See also

- [vastai-workflow.md](vastai-workflow.md) — provider details.
- [cpu-dev.md](cpu-dev.md) — CPU provider details.
- [ci-pipeline.md](ci-pipeline.md) — full pipeline.
- [../13-benchmarks.md](../13-benchmarks.md) — `$/M tokens` is for serving; orthogonal to `$/successful-test` here.
