# CPU Dev Workflow

For Smid's pre-v1 phases the CPU testing story is **hourly cloud only**. We don't stand up always-on bare metal, we don't sign monthly commitments, we don't build a hot-pool dispatcher for the CPU lane. Every CPU run is on-demand: spin up an hourly instance, run the benchmark or kernel test, tear it down. Same R2 artifact bucket and `onstart.sh` runner pattern as the GPU lane.

The Hetzner-style always-hot CI is **explicitly deferred** until empirical CPU run-volume justifies the monthly fixed cost. Until then, hourly is right-shaped: zero standing cost, full SKU breadth, no provisioning lead time. Re-evaluate at the v0.4 → v0.5 boundary.

## Two cloud sources cover the CPU SKU matrix

| Provider | What it covers | Billing | Why |
|---|---|---|---|
| **AWS spot / on-demand** (primary) | Sapphire (`c7i`), Emerald (`c7i` later), Granite (`c8i`, `c8i.metal-48xl` for MRDIMM/PMU/NUMA), Genoa (`c7a`), Bergamo (`m7a`/`c7a` — AWS-exclusive), Turin (`c8a`/`m8a`, when GA), Graviton 3 (`c7g`, AWS-exclusive), Graviton 4 (`c8g`/`m8g`, AWS-exclusive). | Per-second hourly. Spot or on-demand. | Broadest current-gen SKU coverage; cheapest spot; hypervisor exposes AMX/AVX-512/SVE2 fully. Indicative spot $0.06–$0.22/hr virtualized; `.metal-48xl` $2.50–$3.50/hr. |
| **Latitude.sh** (bare-metal-when-needed) | Granite Rapids `c5.metal`-class, 2-socket SPR `m4.metal.large`, Ampere Altra ARM `g3.large.arm`, Genoa `c5.metal`. | Per-second hourly with monthly cap. | API-driven hourly bare metal — fills SKU gaps and gives true bare-metal exposure where needed. $0.40–$5/hr depending on SKU. |
| **Local dev** | Apple M3/M4 via Accelerate framework. | Already-paid. | Pre-merge developer experience for the Apple AMX path. Not part of any CI. |

## Excluded providers (with reasons)

- **Hetzner Robot monthly dedicated.** Break-even is ~150 test-hours/SKU/month at ≥80% saturation; we won't approach that pre-v0.4. Defer.
- **Equinix Metal.** Closing to new public customers per a 2024 announcement.
- **OVH dedicated.** 1–24 h provisioning kills "hourly dev"; only useful for pre-allocated long-lived boxes which we're not doing.
- **EC2 Mac (`mac2-m2.metal`).** 24-hour minimum kills hourly economics. Apple stays local-dev only.
- **GCP bare metal / Azure isolated.** Reserved-only or enterprise-contract; not hourly.
- **Hetzner Server Auction.** No official browse API; only useful for one-off long-lived boxes.

## SKU → provider mapping

| SKU | Provider | Instance / plan | Notes |
|---|---|---|---|
| Sapphire Rapids (Xeon 4th gen, AMX-BF16/INT8) | AWS | `c7i.4xlarge` spot | Virtualized fine for AMX |
| Emerald Rapids (Xeon 5th gen) | AWS | `c7i` later steppings spot | Same AMX |
| Granite Rapids (Xeon 6th gen, AMX-FP16) | AWS or Latitude | `c8i.4xlarge` spot / Latitude `c5.metal` | Virtualized fine for AMX-FP16 |
| Granite Rapids + MRDIMM | AWS | `c8i.metal-48xl` spot / on-demand | Needs `.metal` for memory topology |
| Genoa (EPYC Zen 4) | AWS or Latitude | `c7a.4xlarge` spot / Latitude `c5.metal` | LUT-matmul demo target |
| Bergamo (Zen 4c) | AWS | `m7a.metal-48xl` spot | AWS-exclusive |
| Turin (EPYC Zen 5, full AVX-512) | AWS | `c8a.4xlarge` / `m8a.metal` spot | Verify GA mid-2026 |
| Graviton 3 (Neoverse V1) | AWS | `c7g.4xlarge` spot | AWS-exclusive |
| Graviton 4 (Neoverse V2, SVE2) | AWS | `c8g.4xlarge` spot | AWS-exclusive |
| Ampere Altra (Neoverse N1) | Latitude | `g3.large.arm` | Optional ARM baseline; no SVE2 |
| 2-socket NUMA — SPR | AWS or Latitude | `c7i.metal-48xl` spot / Latitude `m4.metal.large` | Gated on `numa-test` label |
| 2-socket NUMA — Granite | AWS | `c8i.metal-48xl` spot | Gated on `numa-test` label |
| Apple M3/M4 | local dev | dev laptops | Pre-merge only |

## Why virtualized is fine for most tests

| Feature | Hidden by KVM/Nitro? | `.metal` required? |
|---|---|---|
| AMX (BF16 / INT8 / FP16) | No, exposed since 2022 | No |
| AVX-512 full-width (Zen 5) | No | No |
| SVE / SVE2 (Graviton) | No | No |
| DDR5 channel count | Yes (synthetic NUMA) | Yes |
| MRDIMM bandwidth | Yes | Yes |
| PMU / uncore | Mostly yes | Yes |
| Multi-socket | Always hidden | Yes |

So routine kernel correctness / approximate throughput tests run virtualized. Tests that probe memory topology, full PMU counters, or multi-socket NUMA need `.metal` flavors.

## Pipeline (same skeleton as the GPU lane, simpler)

1. Build artifact in a CPU-only Docker builder (no CUDA layer); zstd it; upload to R2 keyed by `${git_sha}/${target}/runner-cpu.tar.zst`.
2. Dispatcher selects an instance via `AwsSpotProvider` or `LatitudeProvider`. Passes cloud-init `user_data` containing the same `onstart.sh` we use for vast.ai, with a `detect-sku.sh` step that emits a canonical SKU string.
3. Instance pulls artifact via R2 presigned URL, runs the test, POSTs result to dispatcher webhook, `shutdown -h now`.
4. Dispatcher reaps via `TerminateInstances` or `DELETE /servers/{id}`.

The dispatcher is **the same Rust service** as for vast.ai; only the `Provider` impl changes. No standing infrastructure beyond the dispatcher itself.

## `detect-sku.sh` (illustrative)

```bash
#!/bin/bash
set -euo pipefail
ARCH=$(uname -m)
case "$ARCH" in
  x86_64)
    VENDOR=$(awk -F: '/vendor_id/{print $2; exit}' /proc/cpuinfo | tr -d ' ')
    MODEL=$(awk -F: '/model name/{print $2; exit}' /proc/cpuinfo | sed 's/^ *//;s/ */-/g')
    HAS_AMX=$(grep -qw amx_bf16 /proc/cpuinfo && echo "+amx" || echo "")
    HAS_AVX512=$(grep -qw avx512f /proc/cpuinfo && echo "+avx512" || echo "")
    echo "x86_64/${VENDOR,,}/${MODEL,,}${HAS_AMX}${HAS_AVX512}"
    ;;
  aarch64)
    MODEL=$(awk -F: '/CPU part/{print $2; exit}' /proc/cpuinfo | tr -d ' ')
    HAS_SVE2=$(grep -qw sve2 /proc/cpuinfo && echo "+sve2" || echo "")
    echo "aarch64/arm/${MODEL}${HAS_SVE2}"
    ;;
esac
```

The detected SKU travels with every result blob — permanent audit trail of "binary X was tested on a machine with these CPU flags." Critical when AMX-FP16 vs AMX-BF16 vs no-AMX paths diverge.

## Cost envelope (variable-only)

For Phase 0 / 1 / 2 (months 1–9) the entire CPU CI line is variable:

- Routine kernel benchmarks at $0.10–$0.20/hr × ~50 hr/month per SKU × 4 must-have SKUs ≈ **$50–$200/month** total.
- Bare-metal-required tests (MRDIMM, PMU, NUMA) at $2–$3.50/hr × ~10 hr/month ≈ **$20–$50/month**.
- Spike during release-candidate runs: cap at **$500/month** via AWS Budgets alarm + dispatcher fan-out cap.

The Hetzner monthly model becomes cost-effective only when steady CPU run-volume crosses ~150 test-hours/SKU/month. We add it then, not now.

## Hot-pool break-even (math, for the future)

If we ever need to revisit the always-hot model:

- Hetzner `AX162-R` Genoa at ~€155/mo = ~$170/mo → **$0.23/saturated-hr** at 100%, $0.46/hr at 50%.
- AWS `c7a.4xlarge` Bergamo-class spot at typical $0.13/hr, ~5%/hr interruption, ~30% per-test boot overhead → effective **$0.014/successful-test** for 5-min tests.
- Hetzner same test (saturated): $0.019/successful-test at 100%, $0.038 at 50%.
- **Crossover: ~150 test-hours/month per SKU.**

## See also

- [vastai-workflow.md](vastai-workflow.md) — sister document for the GPU lane.
- [ci-pipeline.md](ci-pipeline.md) — unified dispatcher.
- [object-storage.md](object-storage.md) — R2 layout.
- [../adr/0011-multi-provider-ci.md](../adr/0011-multi-provider-ci.md) — `Provider` trait rationale; why we deferred Hetzner; why we excluded Equinix / EC2 Mac / OVH / GCP-bare-metal.
