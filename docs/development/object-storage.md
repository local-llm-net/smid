# Object Storage

An **S3-compatible bucket** is the source-of-truth store for everything smid writes during a campaign: build artefacts, analysis bundles, `.smid` binaries, per-run telemetry, failure captures, reproducers, instance heartbeats, and volume inventories. The current default is **Backblaze B2** (`smid-test` in `us-west-000`); Hetzner Object Storage is also supported via the `HETZNER_S3_*` env-var shim. We use S3-compatible storage because:

- S3-compatible API → `aws-sdk-s3` plus an endpoint override works unchanged.
- Storage cost is competitive (B2 ~$0.006/GB-month with 3× free egress relative to stored volume; Hetzner ~€0.005/GB-month flat).
- Egress is cheap on both; the volumes the orchestrator writes are small (telemetry is tiny JSON, artefacts are gated by dedup).
- Per-bucket scoped credentials work the same way on every supported backend.

The code in `crates/smid-storage` is provider-agnostic — any S3-compatible endpoint works via `S3ObjectStore::from_env(endpoint, bucket, region)`. Helpers exist for the two backends we test: `b2_endpoint("us-west-000")` and `hetzner_endpoint("fsn1")` / `hel1` / `nbg1`.

## Where it lives in code

| Crate | Purpose |
|---|---|
| `smid-storage` | Hetzner-aware S3 client + key-layout helpers + record schemas (telemetry, dedup, heartbeats, failure capture, reproducer, volume inventory). |
| `smid-orchestrate` | Reads/writes those records during a campaign. |
| `smid-cli`         | `smid storage list/heartbeats/volume-layout/volume-inventory`, `smid telemetry summary/triage`. |

Read [`crates/smid-storage/src/paths.rs`](../../crates/smid-storage/src/paths.rs) for the canonical key layout in code; everything below mirrors what's there.

## Bucket layout

We use a single Hetzner bucket per environment (default `smid-bucket`). The schema is **stable**: the orchestrator, instance side, and CLI all import the path helpers from `smid_storage::paths`, so layout drift is a compile error rather than a runtime mystery.

```
hetzner://<bucket>/
├── artifacts/<kind>/<hex_prefix>/<full_hex>
│       kind ∈ {smid-binary, analysis-bundle, kernel-cubin, model-weights}
│       content-addressed by blake3; two-level fan-out keeps directory
│       listings sane as the cache grows.
│
├── dedup/<job_hash>                       JSON DedupEntry
│       Pre-flight cache; lookup-hit means "we already ran this exact
│       (smid_binary, gpu_sku, workload, smid_git_sha) combo".
│
├── runs/<run_id>/
│       telemetry.json    TelemetryRecord — provision/compile/bench
│                         seconds, GPU util, throughput, mmlu, cost,
│                         layer label, component tags, outcome.
│       report.md         Optional human-readable run report.
│       capture.json      FailureCapture index (present on failure only).
│       logs/stdout.txt   Captured from the instance.
│       logs/stderr.txt
│       kernel-diff.json  KernelDiffReport (first 32 mismatched
│                         elements per kernel, max abs/rel error).
│       compile.log       nvcc / clang output.
│       reproducer.json   Reproducer — replayable offline against the
│                         CPU reference via `smid replay`.
│
├── reports/<YYYY-MM-DD>/<campaign>.md     campaign dashboard
├── reports/<YYYY-MM-DD>/triage.md         `smid telemetry triage --upload`
│
├── heartbeats/<instance_id>.json          InstanceHeartbeat, refreshed
│       every 30 s by the orchestrator. Orphan detector lists this
│       prefix at start-up; any record older than `--orphan-after-s`
│       names an instance to terminate.
│
└── inventory/<volume_id>/<unix_ts>.json   VolumeInventory — recursive
        walk of `/persistent` on the vast.ai volume. Lets us audit that
        paid storage survived an instance teardown. Written by
        `smid storage volume-inventory` on the instance.
```

## Schemas at a glance

All records below are JSON. The Rust definitions live in `crates/smid-storage/src/`.

| Record | Defined in | Written by | Read by |
|---|---|---|---|
| `TelemetryRecord` | `telemetry.rs` | `Orchestrator::run_job` | `smid telemetry summary`, `triage` |
| `DedupEntry` | `dedup.rs` | `Orchestrator::run_job` on success | `Orchestrator::run_job` pre-flight |
| `InstanceHeartbeat` | `heartbeat.rs` | 30-s background task | orphan detector at orchestrator start |
| `FailureCapture` | `failure.rs` | instance-side runner | `smid replay`, triage |
| `KernelDiffReport` | `failure.rs` | L1 verifier | `smid replay`, triage |
| `Reproducer` | `failure.rs` | L1 verifier | `smid replay` (and Claude Code reading offline) |
| `VolumeInventory` | (in `smid-orchestrate`) `inventory.rs` | `smid storage volume-inventory` | `smid storage list inventory/`, future diff tool |

## Credentials

The S3 client reads five env vars. `smid_storage::S3ObjectStore::from_s3_env()` parses them and errors loudly if endpoint or bucket is unset. The CLI's `open_storage()` prefers these, falling back to the older `HETZNER_S3_*` names when `S3_ENDPOINT` is missing — so existing Hetzner setups keep working without a rename.

| Variable | Purpose |
|---|---|
| `S3_ENDPOINT` | e.g. `https://s3.us-west-000.backblazeb2.com` (B2) or `https://fsn1.your-objectstorage.com` (Hetzner) |
| `S3_BUCKET`   | bucket name, e.g. `smid-test` |
| `S3_REGION`   | provider region code, e.g. `us-west-000` (B2 Sacramento) or `eu-central` (Hetzner). Defaults to `us-east-1` if unset. |
| `AWS_ACCESS_KEY_ID` | provider access key |
| `AWS_SECRET_ACCESS_KEY` | provider secret |

The AWS SDK requires the region string for sigv4. For B2 the region in the endpoint URL must match the `S3_REGION` value or signatures fail; for Hetzner the value is signed but ignored by the server.

For local use, copy the checked-in template to the repository root, fill it
without committing it, and export its values into the current shell:

```sh
cp scripts/.env.example .env.local
$EDITOR .env.local
set -a
source .env.local
set +a
```

The raw smoke script auto-loads root `.env.local`; the `smid` CLI intentionally
uses only its process environment. Never paste secrets into progress entries,
campaign YAML, shell history, or command arguments.

### Default: Backblaze B2 `smid-test` (`us-west-000`)

The smoke phase uses a single B2 bucket named `smid-test` in region `us-west-000` (B2 regions are pinned per account — the operator's account happens to be in `us-west-000`, not `us-west-004`). Helpers:

- `smid_storage::b2_endpoint("us-west-000")` → `https://s3.us-west-000.backblazeb2.com`
- `smid_storage::hetzner_endpoint("fsn1")` → `https://fsn1.your-objectstorage.com`

Validate the live connection round-trip end-to-end with:

```sh
smid storage ping              # put/get/delete under _ping/<unix_ms>
```

The bucket is created out-of-band via the B2 console — smid never calls `CreateBucket`. Application keys should be scoped to a single bucket (`listBuckets, listFiles, readFiles, writeFiles, deleteFiles`) so a leaked key can't enumerate or touch other tenants.

## Content addressing

Artifact keys use `<kind>/<hex_prefix_2>/<full_blake3>` to keep directory listings tractable. The artifact's content hash *is* the key; we never overwrite. New version → new key. Dedup markers point at run ids, not at artifact hashes, so a single artifact can be the "winning" result for many `(gpu_sku, workload)` combinations.

## Concurrency and atomicity

S3 `PUT` is single-object atomic. We use that as the primitive for every write — there is no read-modify-write loop that could race. Heartbeats deliberately overwrite the same key every 30 s (the value is "last_seen", so a stale write is no worse than no write). Telemetry is write-once per run.

## Tests use an in-memory backend

`smid_storage::backend::InMemoryObjectStore` implements the same `ObjectStore` trait; the orchestrator's full state-machine tests run against it in-process. Production swaps in `S3ObjectStore` with one line — the trait keeps the two paths bit-for-bit equivalent at the call sites.

## What this store does NOT do

- **No automatic TTL.** Nothing in the orchestrator deletes objects. Cleanup is an explicit operator action via (forthcoming) `smid storage gc-remote`. Telemetry never expires.
- **No object-store credential propagation to the instance.** The instance gets a short-lived presigned URL for each artifact it needs, minted by the orchestrator. We never put long-lived Hetzner creds on a vast.ai box.
- **No backup.** Hetzner replicates objects across the bucket's region; for everything in `artifacts/` the data is reproducible from source. Telemetry is small enough that we'll snapshot it to a separate cold archive once volume warrants.

## See also

- [vastai-workflow.md](vastai-workflow.md) — the instance side of the flow.
- [autonomous-loop.md](autonomous-loop.md) — the agent playbook that drives the whole loop.
- [`crates/smid-storage/src/paths.rs`](../../crates/smid-storage/src/paths.rs) — canonical key layout in code.
- [../09-storage.md](../09-storage.md) — the in-process side (rkyv + sled).
