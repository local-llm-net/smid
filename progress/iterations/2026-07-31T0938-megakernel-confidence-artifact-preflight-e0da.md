# megakernel-confidence-artifact-preflight
kind: iteration   agent: dipankar   ts: 2026-07-31T09:38:54Z
files: [campaigns/megakernel-confidence.yaml:1]

## Result

Published and live-preflighted the immutable Linux artifact for the paired megakernel confidence batch.

## Artifact

- Source commit: `c63faaebd602f6e3abbda022ec370786526fcae3`
- Object key: `artifacts/smid-binary/47/47f3ab24932de6569f62b81ed1d89331636ec5851ab996e47b7c5edaffd469de`
- Bytes: `32387592`
- SHA256: `8636166103188a807eee59ed6bb5dc002a3c599b8fc36030a6a9749f1450dd85`
- Maximum required GLIBC symbol: `GLIBC_2.30`
- Packaged binary validation: L1 `38/38`; L2 `17/17`

## Live no-spend preflight

- Storage artifact present in `smid-test`.
- Account state: zero active instances, zero smid-labelled instances, zero volumes.
- H100 SXM: two compatible spot offers; cheapest `$1.0065/hr`.
- L4: two compatible spot offers; cheapest `$0.2689/hr`.
- Projected full-wall spend: `$0.43`.
- Campaign session ceiling: `$20`; effective layer-capped selected-plan ceiling: `$3`.
- Preflight passed without `--confirm-spend`; no instance was provisioned.

## Next

Execute the two-job batch only through the explicit spend-confirmed path, ingest both `confidence.json` records, and use cross-SKU speedup plus launch telemetry to decide the default megakernel policy.
