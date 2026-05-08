# ADR 0005 — vast.ai + Cloudflare R2 for GPU CI

- Status: Accepted
- Date: planning phase

## Context

CUDA testing requires real GPUs. Available providers:

| Provider | Spot / cheap tier | Marketplace breadth | Notes |
|---|---|---|---|
| **vast.ai** | Yes, deepest discounts | Largest marketplace, 1000s of hosts | Lowest $/hr. No native job-completion webhook. |
| Lambda Labs | On-demand only (no spot) | Curated, reliable | 2–3× more expensive |
| RunPod | "Community Cloud" cheap tier | Large; better UX than vast | ~10–25% pricier on equivalent GPUs |
| TensorDock | Spot tier exists | Mid-size marketplace | Worse niche-GPU availability |
| CoreWeave | Reserved/contract | Hyperscaler-style | Min-commit pricing wrong shape for CI |
| Crusoe | On-demand, energy-discounted | Mid | H100 supply OK; not marketplace-cheap |

For artifact distribution to those rented boxes, the choice is between:

- **AWS S3** — $0.023/GB-mo storage; $0.05–$0.09/GB egress. Egress eats us alive at our 70B-class artifact pull patterns.
- **Cloudflare R2** — $0.015/GB-mo storage; **$0 egress**. S3-API-compatible.
- **Backblaze B2** — $0.006/GB-mo storage; $0.01/GB egress (free up to 3× monthly storage); awkward at burst.
- **Wasabi** — $0.0069/GB-mo; free egress with caveats (90-day min retention; egress < stored bytes/mo).

## Decision

**vast.ai for GPU CI; Cloudflare R2 for artifact distribution.**

- vast.ai is the cheapest reliable source of CUDA spot capacity (30–60% under RunPod / Lambda / CoreWeave) with an open API.
- R2 is decisive on egress: 70B-class artifacts get pulled onto rented boxes repeatedly during a benchmark-day burst; S3 egress would cost more than the GPUs.

We codegen a Rust client from vast.ai's Swagger spec via [`progenitor`](https://github.com/oxidecomputer/progenitor) (Oxide's `async`/`reqwest` generator). RunPod is the documented fallback if vast.ai becomes unreliable.

## Consequences

### Positive

- **Lowest $/successful-test** in the market.
- **API-driven.** vast.ai exposes the offer marketplace via a stable REST API. We can search, bid, provision, and tear down programmatically.
- **Free egress** at R2 means a 140 GB artifact pulled onto 20 instances costs $0 in network — vs ~$140 on S3.
- **R2 is S3-API-compatible.** `aws-sdk-rust` and `rclone` work with an endpoint override.
- **Cloud-portability.** Both vast.ai and R2 are independent of AWS / GCP / Azure lock-in.

### Negative

- **No first-party Rust SDK** for vast.ai. We codegen from Swagger; minor cleanup expected.
- **No native job-completion webhook.** The runner POSTs success/failure to our dispatcher webhook; this is fine but is one more thing to implement vs. a managed CI.
- **vast.ai reliability variance is real.** Spot interruptions are common; some hosts reclaim instances opportunistically. We handle via idempotent retries and `reliability ≥ 0.95` filter on offer search.
- **vast.ai support is community-grade.** When something breaks, we don't have an enterprise SLA. This is OK for CI but would be unacceptable for prod hosting (which we don't do — Smid is self-hosted by customers).

### Neutral

- We retain RunPod as a documented fallback. If vast.ai breaks for a month, we re-aim the dispatcher's `Provider` impl.

## Cost-control tactics

Documented in [../development/cost-model.md](../development/cost-model.md). Highlights:

1. **A100 40 GB spot is the default lane** at ~$0.30/hr.
2. **Bid 1.3–1.5× the floor**; reliability ≥ 0.95.
3. **Idle-timeout teardown** on every instance.
4. **No native vast.ai webhook → onstart-script POST** to our dispatcher.
5. **Free egress via R2** removes the largest cost variable.

## Alternatives considered

### Lambda Labs

Curated, reliable, no spot. 2–3× more expensive. Better for production training, not CI churn.

### RunPod

Slicker API; ~10–25% pricier. Documented as fallback.

### CoreWeave

Hyperscaler-style; reserved/contract. Min-commit pricing is wrong shape for our bursty CI.

### Modal / Replicate

Managed function-as-a-service-style; the abstractions don't fit a "build a binary, push to a remote box, run a benchmark" loop. Useful for one-off compute, not Smid's CI shape.

### S3 + AWS Spot for both compute and storage

Discussed: keep everything in AWS. Killed by egress: even with same-account egress, the Smid-binary pull pattern costs more than vast.ai + R2 combined.

### Hetzner / dedicated bare metal for GPU CI

Not really an option — Hetzner's GPU offering is thin and expensive at the H100 tier. No marketplace.

## See also

- [../development/vastai-workflow.md](../development/vastai-workflow.md).
- [../development/object-storage.md](../development/object-storage.md).
- [../development/cost-model.md](../development/cost-model.md).
- [adr/0011-multi-provider-ci.md](0011-multi-provider-ci.md) — the broader `Provider`-trait architecture.
