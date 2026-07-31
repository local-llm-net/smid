# prefill-ab-confidence-artifact
kind: iteration   agent: dipankar   ts: 2026-07-31T11:04:11Z
files: [campaigns/megakernel-confidence.yaml:1]

## Outcome

Pinned the H100/L4 confidence batch to the first portable binary that contains
both indexed ragged ArgMax and its same-engine prefill A/B telemetry.

## Artifact

- Source: `1ff71e63ab0f7e29bf63055e5f27d9a3c4a25331`.
- Object key:
  `artifacts/smid-binary/b5/b572e0d77984c3bb16b84505c4fdec326cf8cb96d58cfd87ba54666a05411540`.
- Size: 32,570,760 bytes.
- SHA-256:
  `eed4b269fb05aa3d2924c6152d4738a1a2e373beb9517d5bd6da8206258370bf`.
- Maximum required glibc symbol: `GLIBC_2.30`.
- Packaged validation: L1 39/39 and L2 17/17.

## Read-only preflight

- Binary present in `smid-test`; no model artifact required.
- Zero Smid-labelled instances and zero account volumes.
- One compatible H100 offer at `$2.6689/hr`; two L4 offers, cheapest
  `$0.2719/hr`.
- Projected full-wall spend `$0.98`; effective hard cap `$3.00`.
- No GPU instance was provisioned.
