# ADR 0011 — Multi-provider CI behind a `Provider` trait

- Status: Accepted
- Date: planning phase

## Context

GPU CI runs on vast.ai (per ADR 0005). CPU CI requires a different shape: vast.ai's CPU offering is thin; AWS spot is the natural fit; bare-metal-when-needed cases (MRDIMM, full PMU, multi-socket NUMA) need a different provider again.

We don't want a provider-specific dispatcher per substrate; we want one dispatcher with multiple Provider impls.

## Decision

**One Rust dispatcher, a `Provider` trait, and three impls in v0.4 onward:**

- `VastAiProvider` — GPU spot, Phase 0 onward.
- `AwsSpotProvider` — CPU spot (primary CPU lane), Phase 3 onward.
- `LatitudeProvider` — CPU bare metal (bare-metal-when-needed lane), Phase 3 onward.

**Always-hot Hetzner Robot dedicated** as a fourth Provider impl is **explicitly deferred**. Break-even is ~150 test-hours/SKU/month at ≥80% saturation; we won't approach that pre-v0.4. Re-evaluate at v0.4 → v0.5 boundary.

## Consequences

### Positive

- **One control plane.** Same dispatcher, same R2 artifact protocol, same `onstart.sh` runner, same `$/successful-test` accounting (split GPU vs CPU because unit economics differ).
- **One trait to implement.** A new provider is a `~300-line` impl plus configuration. No dispatcher rewrites.
- **One queue.** Jobs carry SKU constraints; the dispatcher routes to the cheapest Provider that satisfies the constraint.
- **Testable.** Each Provider impl has its own unit tests against fixtures; the dispatcher's logic is tested independently.

### Negative

- **More impls means more code to maintain.** vs. vast.ai-only would have been simpler. We accept this; the alternative is two separate dispatchers, which is worse.
- **Provider catalog drift.** SKU names change (Latitude renames `c4.large.x86` periodically; AWS deprecates; vast.ai's offer-search filters evolve). Mitigation: each Provider impl verifies the SKU identity post-boot via `detect-sku.sh`, not trusting the catalog name.

## The `Provider` trait

```rust
// Illustrative — actual definition lands in Phase 0 Lane D.
pub trait Provider: Send + Sync {
    /// List the offers (price + SKU pairs) currently available.
    async fn list_offers(&self, filter: &OfferFilter) -> Result<Vec<Offer>>;

    /// Provision a box. Returns once provisioning has *started* — box may not be booted yet.
    async fn provision(&self, offer: &Offer, params: &ProvisionParams) -> Result<BoxHandle>;

    /// Tear down a box. Idempotent.
    async fn terminate(&self, handle: &BoxHandle) -> Result<()>;

    /// Stream logs for debug.
    async fn logs(&self, handle: &BoxHandle) -> Result<impl AsyncRead>;

    /// Some providers are persistent (Hetzner monthly, if we add it); most aren't.
    fn is_persistent(&self) -> bool;
}

pub struct ProvisionParams {
    pub image: String,
    pub onstart: String,
    pub env: BTreeMap<String, String>,
    pub disk_gb: u32,
    pub max_lifetime: Duration,
    pub bid_strategy: BidStrategy,
}
```

## Excluded providers (with reasons recorded)

- **Equinix Metal** — closing to new public customers per a 2024 announcement. Treat as legacy.
- **OVH dedicated** — 1–24h provisioning kills "hourly dev"; only useful for pre-allocated long-lived boxes, which we're not doing.
- **EC2 Mac (`mac2-m2.metal`)** — 24-hour minimum kills hourly economics. Apple stays local-dev only.
- **GCP bare metal / Azure isolated** — reserved-only or enterprise-contract; not hourly.
- **Hetzner Server Auction** — no official browse API; only useful for one-off long-lived boxes.

## Why we deferred Hetzner monthly

The agent research summary:

- Hetzner `AX162-R` Genoa at ~€155/mo = ~$170/mo → ~$0.23/saturated-hr at 100% utilization.
- AWS `c7a.4xlarge` Bergamo-class spot at $0.13/hr typical, ~5%/hr interruption rate, ~30% per-test boot overhead → ~$0.014/successful-test for 5-min tests.
- Hetzner same test (saturated): ~$0.019/successful-test at 100%, $0.038 at 50%.
- **Crossover is ~150 test-hours/month per SKU.**

Below 150 hours, AWS spot wins. Above, Hetzner wins (and gets predictable cost cap, no interruption, NUMA stability, no cold-start overhead). We are **far below 150 hours/SKU/month** pre-v0.4 — typically ~50 hours/SKU/month routine kernel benchmarks.

Re-evaluate at the v0.4 → v0.5 boundary when we know empirical run-volume.

## Why Apple is local-dev only

EC2 Mac has a 24-hour minimum charge. A 30-minute test would burn 24 hours of a $0.65/hr instance = $15.60. Doesn't fit "hourly dev." Apple developers run tests locally on their dev machines; that's the only realistic path.

## See also

- [../development/cpu-dev.md](../development/cpu-dev.md).
- [../development/vastai-workflow.md](../development/vastai-workflow.md).
- [../development/ci-pipeline.md](../development/ci-pipeline.md).
- [adr/0005-vastai-r2-for-gpu-ci.md](0005-vastai-r2-for-gpu-ci.md).
