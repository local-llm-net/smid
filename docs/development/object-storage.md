# Object Storage

Cloudflare R2 is the source-of-truth store for build artifacts, analysis bundles, calibration sets, and benchmark result blobs. Free egress is decisive at our scale: a 70B-class artifact is ~140 GB and gets pulled onto rented test boxes repeatedly during a benchmark-day burst. S3 egress at ~$0.05–$0.09/GB would cost more than the GPUs.

| Provider | Storage $/GB-mo | Egress $/GB | Notes |
|---|---|---|---|
| **Cloudflare R2** | ~$0.015 | **$0** | Class-A ops $4.50/M, Class-B $0.36/M. **Chosen.** |
| AWS S3 (Standard) | ~$0.023 | $0.05–$0.09 | Egress kills you fast |
| Backblaze B2 | ~$0.006 | $0.01 (free up to 3× monthly storage) | Cheaper storage; egress metered |
| Wasabi | ~$0.0069 | $0 (with caveats) | 90-day min retention; egress-cap |

R2 is S3-API-compatible: `aws-sdk-rust` and `rclone` work with an endpoint override.

## Bucket layout

We use one bucket per environment plus one for benchmark results.

```
s3://smid-artifacts/                    # build outputs
├── <git_sha>/
│   ├── <target>/                       # x86_64-cuda12.6-h100, x86_64-genoa, aarch64-graviton4
│   │   ├── runner.tar.zst               # CI runner agent + binary
│   │   ├── manifest.json                # what's in the archive
│   │   └── checksums.txt
│   └── ...
└── lifecycle: 14-day delete on PR builds; permanent on tagged releases

s3://smid-bundles/                      # analysis + selection caches
├── analysis/
│   └── <ab>/<cdef>/<full-blake3>.bundle
├── selection/
│   └── <ab>/<cdef>/<full-blake3>.selection
└── lifecycle: tag-based retention (90 days unless tagged "release")

s3://smid-binaries/                     # final .smid artifacts
├── <model_id>/<smid_version>/<target>/<full-blake3>.smid
└── lifecycle: tag-based retention

s3://smid-calibration/                  # calibration sets (with PII review)
├── public/                              # default sets shipped with Smid
└── customer/<customer_id>/             # restricted-access; per-customer creds

s3://smid-bench/                        # benchmark result blobs
├── <release_tag>/<workload>/<sku>/
│   ├── summary.md
│   ├── summary.json
│   ├── traces/
│   └── plots/
└── lifecycle: never delete
```

## Content addressing

Keys under `bundles/`, `binaries/` are `<first-2-of-hex>/<next-4-of-hex>/<full-hex>.<ext>`. The two-level fan-out keeps R2 directory listings reasonable as the cache grows.

The artifact's content hash *is* the key; we never overwrite. New version → new key. Old keys age out via lifecycle policy.

## Presigned URLs

The dispatcher mints presigned R2 URLs with 60-minute TTL and ships them to the rented box via `onstart.sh` env vars:

```bash
export ARTIFACT_URL="https://<r2-domain>/...sha=...&expires=..."
curl -fsSL "$ARTIFACT_URL" | zstd -d | tar -xf - -C /workspace
```

This avoids putting R2 credentials on the rented box. The presigned URL is read-only and time-bounded.

For result uploads (the box → R2 direction), we mint a separate presigned PUT URL.

## Why R2 over S3

Numerical: at our scale, S3 egress would be 5–10× R2's storage cost. Concrete:

- A 70B model artifact is ~140 GB.
- A benchmark day pulls it onto ~20 test instances.
- Egress: 2.8 TB at $0.05/GB = $140 per benchmark day on S3.
- Egress: 2.8 TB at $0/GB = $0 on R2.

R2's storage cost is also competitive with S3 Standard (~$0.015 vs ~$0.023/GB-mo). R2 wins on both axes.

## Why not B2

Backblaze B2 has cheaper storage (~$0.006/GB-mo) but egress is metered (free only up to 3× monthly storage). For a 1 TB cache, that's 3 TB/mo free — which works for normal CI but breaks during benchmark-day spikes. Operationally, the simplicity of R2's $0 egress is worth the small storage premium.

## Concurrency and atomicity

R2 supports the standard S3 atomic-write pattern: PUT to a temp key, COPY to the final key, DELETE the temp. The compiler's CAS layer (sled) records the final key only after the COPY succeeds. The result: no half-uploaded artifacts visible to readers.

For the cache index (sled), the `BlobStore::cas` operation tracks `InFlight` → `Local` / `Remote` transitions so two compilers racing to compute the same artifact deduplicate (one wins, the other reads the cached result).

## Rate limits and quotas

R2 is generous (~$50/mo of class-A ops at our scale). We monitor:

- Class-A op count (PUT, POST, COPY) — ~5,000/day during normal CI.
- Class-B op count (GET, HEAD) — ~50,000/day.
- Storage in TB.

If any of these starts to grow non-linearly, we investigate before paying the bill.

## Backup

R2 is the single source of truth, but R2 itself replicates objects across multiple data centres. We don't run a separate backup; the data is reproducible from inputs (recompile the artifact, regenerate the bundle).

The exception is **calibration sets**, which are not always reproducible (they're samples from a moving production distribution). We snapshot calibration sets to S3 Glacier on each `smid calibration build` run, with 90-day retention. This is the only place we use AWS S3.

## Credentials

- Dispatcher creds: full R/W on `smid-artifacts`, `smid-bundles`, `smid-binaries`, `smid-bench`. Stored in a secret manager (1Password / AWS Secrets Manager).
- Runner box creds (per-job, scoped read-only via presigned URL): no stored creds.
- Customer-calibration creds: per-customer access keys, stored in customer's namespace, scoped to `smid-calibration/customer/<their_id>/` only.

## See also

- [vastai-workflow.md](vastai-workflow.md) — uses presigned URLs to feed boxes.
- [cpu-dev.md](cpu-dev.md) — same.
- [ci-pipeline.md](ci-pipeline.md) — full pipeline.
- [../09-storage.md](../09-storage.md) — the in-process side (rkyv + sled).
