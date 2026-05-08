# vast.ai Workflow

vast.ai is the GPU lane substrate. It is the cheapest reliable source of CUDA spot capacity (30–60% under RunPod / Lambda / CoreWeave), with an open API and a deep marketplace. We drive it from the dispatcher's `VastAiProvider` impl.

This doc covers the API surface, the bootstrap pattern, the cost-control tactics, and where the integration lives.

## The REST API

Base: `https://console.vast.ai/api/v0/`. Auth via `Authorization: Bearer <API_KEY>` or `?api_key=`.

| Purpose | Method | Path |
|---|---|---|
| Search marketplace offers | `PUT` | `/bundles/` (body = JSON query) |
| Create instance from offer | `PUT` | `/asks/{id}/` (body = image, env, onstart, disk) |
| List my instances | `GET` | `/instances/` |
| Stop instance | `PUT` | `/instances/{id}/` (`{"state":"stopped"}`) |
| Start (resume) instance | `PUT` | `/instances/{id}/` (`{"state":"running"}`) |
| Destroy instance | `DELETE` | `/instances/{id}/` |
| Show machine logs | `GET` | `/instances/request_logs/{id}/` |
| SSH credentials | `GET` | `/instances/{id}/` (read `ssh_host`, `ssh_port`) |
| Set bid price (interruptible) | `PUT` | `/instances/bid_price/{id}/` |

The PUT-with-JSON style is unusual but stable; it has not changed in years. Source: vast.ai REST docs (`docs.vast.ai/api`) and the `vast-python` CLI's `--explain` flag.

## SDK / client

There is **no first-party Rust SDK**. We codegen one from the Swagger spec at `console.vast.ai/api/v0/swagger.json` using [`progenitor`](https://github.com/oxidecomputer/progenitor) (Oxide's `async`/`reqwest`-based generator). The result lives in `crates/vastai-client/`.

For ad-hoc operator commands (e.g., listing offers from a terminal), we shell out to the official Python `vastai` CLI:

```
$ vastai search offers --raw 'gpu_name=H100 reliability>0.95 dph_total<2.0' | jq ...
```

## Image / Docker registry

vast.ai pulls Docker images on the host before the container starts.

- **Docker Hub:** anonymous or with `image_login` creds.
- **GHCR / ECR / GAR:** supported via `image_login` (username + token). ECR works if you pass a freshly-minted ECR token; we have a periodic refresh helper because tokens are 12-hour TTL.

We keep our runner image small (slim CUDA runtime, no toolchain) and ship the actual Smid binary + test harness via R2. A hot offer that has previously pulled our image cold-starts in ~10s; cold pulls of a 10 GB image are 60–180s.

## Pricing models

- **On-demand:** fixed `$/hr`, host cannot evict you.
- **Interruptible (spot):** you set a max bid; you pay the clearing price (typically 50–70% under on-demand). If a higher bidder appears, you're paused (instance state = `stopped`, disk preserved, eventually GC'd).
- **No reserved / committed pricing tier.** Pure marketplace.

## Bid strategy

- **Bid 1.3–1.5× the floor** to minimize evictions while still capturing the spot discount.
- **Filter on `reliability ≥ 0.95` and `dlperf ≥ 30`** in the offer search — low-reliability hosts evict often and waste your image pull.
- **Idempotent retries** — structure the test runner so eviction at any point is recoverable: re-run from the artifact, not from a partial state.

## Default lane = A100 40 GB spot

For most tests, A100 40 GB is the default lane:

- Typical spot rate: **$0.30–$0.40/hr**.
- A 5-min test is ~$0.025.
- Plenty of supply on vast.ai.

Escalate to **H100 PCIe spot** ($0.70/hr) only for tests that exercise SM_90-specific features (FP8 tensor cores, TMA, distributed shared memory). Escalate to **H200** ($2.00 spot) only for tests requiring the larger HBM. Escalate to **B200** on-demand only when FP4 codegen needs verification — spot inventory is thin until mid-2026.

> **A100 plays two roles.** From Phase 0 onward A100 is the *default test substrate* — Phase 0–3 binaries built for H100 run on A100 in compatibility mode (Hopper-class backend, FP8 disabled). A100 only becomes a *first-class production backend* with target-aware selection retuning in v0.5 (Phase 4); see [../targets/hardware-matrix.md](../targets/hardware-matrix.md). When this doc says "default test lane", we mean the test substrate, not the backend target.

## The bootstrap pattern (`onstart.sh`)

vast.ai's bootstrap mechanism is the `onstart` script you pass at create time. It runs as root inside the container after the image starts. There is **no native job-completion webhook** — you implement that yourself.

```bash
#!/bin/bash
# onstart.sh
set -euo pipefail

# R2 creds, scoped read-only, injected via env
export AWS_ACCESS_KEY_ID="$R2_KEY"
export AWS_SECRET_ACCESS_KEY="$R2_SECRET"
export AWS_ENDPOINT_URL="https://<acct>.r2.cloudflarestorage.com"

# Pull the runner agent and the test artifact
aws s3 cp "s3://smid-artifacts/${BUILD_SHA}/runner.tar.zst" /tmp/
zstd -d /tmp/runner.tar.zst -c | tar -xf - -C /workspace

# Run the tests
/workspace/run-tests.sh \
  && curl -X POST "$CALLBACK_URL" -d '{"sha":"'$BUILD_SHA'","status":"pass"}' \
  || curl -X POST "$CALLBACK_URL" -d '{"sha":"'$BUILD_SHA'","status":"fail"}'

# Hard timeout backstop: kills the box after 30 min if the runner hangs
( sleep 1800 && shutdown -h now ) &

# Tell vast.ai we're done; control plane will DELETE the instance on webhook
shutdown -h now
```

There is no cloud-init equivalent; the `onstart` script + a slim image is the canonical pattern.

## The dispatcher loop

```text
loop {
  let q = queue.depth();
  let active = instances.iter().filter(|i| i.busy()).count();
  let idle   = instances.iter().filter(|i| i.idle_secs() > timeout(i.sku)).collect();

  if q > 0 && active < instances.len() { dispatch_next(); }
  if q > 0 && active == instances.len() && budget_allows() { spawn_one(); }
  for i in idle { destroy(i); }

  // Saturation invariant — alarm if violated for > 5 min
  assert!(q == 0 || active == instances.len(), "GPUs idle while queue non-empty");
}
```

## Hot pool vs. on-demand spawn

Worked example:

- Spawn cold: ~90s overhead per test (image pull + onstart). At $1/hr A100, that's ~$0.025 wasted per test.
- Hot pool of 4 A100 spot at $0.30/hr = $1.20/hr idle baseline. Breaks even at ~48 tests/hr.

For Smid pre-v0.4, **start with on-demand spawn**. Add a hot pool only once measured spawn overhead dominates per-test cost (i.e., once we're sustaining > 48 tests/hr in normal CI flow).

## Idle-timeout teardown

Always set a hard timeout in `onstart.sh` (`( sleep 1800 && shutdown -h now ) &`) so a hung runner doesn't burn $/hr forever. The dispatcher additionally tracks per-instance idle time and tears down at a configurable threshold:

- 5-minute window on cheap SKUs (A100, L40S).
- 2-minute window on expensive SKUs (H100, H200, B200).

## Cost telemetry

Every test result includes `(provider, sku, instance_id, cost_estimate_usd)`. The dispatcher rolls these up into:

- **`$/successful-test`** (lead metric).
- **Per-PR `$-spend`** with a fan-out cap.
- **Daily $-spend per SKU class.**
- **Saturation rate** of the active fleet.

Reported via Prometheus + a Grafana dashboard. See [cost-model.md](cost-model.md).

## Failure modes

- **Spot interruption mid-test.** Idempotent retry (re-queue the job). Tests > 5 min only schedule on on-demand instances.
- **Image pull stalls.** Catch via `onstart.sh` timeout; let dispatcher reap.
- **vast.ai API hiccup.** `progenitor`-generated client wraps `reqwest` retries with exponential backoff for 5xx.
- **Webhook doesn't fire** (network blip from the rented host). Dispatcher polls instance state every 30s; if the instance is `stopped` or destroyed, mark the test failed.

## See also

- [object-storage.md](object-storage.md) — R2 layout the runner reads from.
- [ci-pipeline.md](ci-pipeline.md) — full unified pipeline.
- [cost-model.md](cost-model.md) — `$/successful-test` math.
- [../adr/0005-vastai-r2-for-gpu-ci.md](../adr/0005-vastai-r2-for-gpu-ci.md) — why vast.ai over RunPod / Lambda / CoreWeave / Crusoe.
