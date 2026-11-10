# GPU operations

The canonical path is local build/input preparation → Hetzner Object Storage →
Vast preflight → confirmed paid campaign. No workflow auto-sources an env file.

## Credentials

Copy `.env.example` to a private file and pass it with `--env-file`. Use a
bucket-scoped Hetzner key and a scoped Vast key. Vast recommends Bearer
authentication and scoped API keys in its
[API-key guide](https://docs.vast.ai/guides/reference/api-keys); the typed
client follows that contract and never puts keys in URLs.

Required names:

```text
VASTAI_API_KEY
SMID_STORAGE_ENDPOINT
SMID_STORAGE_BUCKET
SMID_STORAGE_REGION
SMID_STORAGE_ACCESS_KEY
SMID_STORAGE_SECRET_KEY
```

Never commit the populated file, print secret values, embed credentials in
campaign YAML, or pass secrets as command-line arguments.

## Preflight

```bash
cargo xtask doctor --env-file .env.local --online
cargo xtask storage ping --env-file .env.local
cargo xtask vast status --env-file .env.local
cargo xtask launch
cargo xtask launch --env-file .env.local --preflight
```

`launch` without a mode is an offline dry-run. Preflight checks remote
artifacts, existing resources, compatible offers, and projected spend without
provisioning.

## Artifact publication

```bash
cargo xtask storage publish \
  --env-file .env.local \
  --file .cache/smid/artifacts/smid \
  --kind smid-binary

cargo xtask storage inventory \
  --env-file .env.local \
  --prefix artifacts/
```

Artifact keys are BLAKE3 content addressed. Existing keys are not uploaded
again. Large files use multipart upload below Hetzner's 5 GB single-PUT limit;
Hetzner documents the limit and 10,000-part ceiling in its
[object FAQ](https://docs.hetzner.com/storage/object-storage/faq/buckets-objects/).
Remote deletion is not part of unattended workflows. Inventory first and use
the provider's lifecycle controls for abandoned multipart uploads.

## Paid launch

```bash
cargo xtask launch \
  --env-file .env.local \
  --binary-key artifacts/smid-binary/<prefix>/<hash> \
  --confirm-spend
```

Before confirmation, read the expanded job count, offer, per-job ceiling,
session ceiling, and full-wall projection. Do not increase a ceiling just to
make a failing experiment finish. Prefer a cheaper focused component campaign
when the hypothesis does not require end-to-end L4.

## Cleanup and incidents

Inventory is read-only:

```bash
cargo xtask vast orphans --env-file .env.local
```

Destruction has two explicit flags and only targets labels beginning `smid-`:

```bash
cargo xtask vast orphans \
  --env-file .env.local \
  --destroy --confirm-destroy
```

After every paid run verify that the instance is gone, the report/failure
capture exists, spend is recorded, and the local progress entry was created.
If a host hangs, preserve the `.STARTED` beacon and periodic logs, quarantine
the offer ID, destroy the instance, and diagnose locally before another launch.

Retrieve and validate the benchmark artifact without ad-hoc S3 commands:

```bash
cargo xtask storage fetch \
  --env-file .env.local \
  --key runs/<run-id>/benchmark.json \
  --output .cache/smid/artifacts/<run-id>/benchmark.json

cargo xtask saturation validate \
  --report .cache/smid/artifacts/<run-id>/benchmark.json
```

Fetch preserves an existing local file unless `--overwrite` is explicit. The
north-star remote benchmark requires at least ten valid measured-window samples
for both Smid and vLLM, so a successful report cannot silently contain the old
all-zero telemetry placeholders. Compare both stacks before choosing the next
profiler workload; high GPU busy still does not prove high SM occupancy.

The current onstart path still supplies bucket-scoped credentials to the
disposable instance for dynamic log names. Fixed inputs and beacons use
presigned URLs. Eliminating the remaining long-lived container credential is a
tracked preview exit item; until then, use a dedicated bucket/key and rotate it
after suspected exposure.
