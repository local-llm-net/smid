# greedy-prefill-confidence-artifact
kind: iteration   agent: dipankar   ts: 2026-07-31T10:35:28Z
files: [campaigns/megakernel-confidence.yaml:1]

## Outcome

Rebuilt and repinned the H100/L4 confidence campaign so its artifact now
contains the device-side greedy-prefill ArgMax path.

## Artifact

- Source: `512c7ea2038d9c81797ec0aca4d111e02b6aba6f`.
- Object key:
  `artifacts/smid-binary/a2/a200ce6aeeb0bc8e678ebcfb687735ac5aa50511ef20de60ce6ae707d6a54aaf`.
- Size: 32,536,104 bytes.
- SHA-256:
  `c66909c1cc0f528ac0d6ed062422f1f6d054d696493b7099ad884f14493b8010`.
- Maximum required glibc symbol: `GLIBC_2.30`.
- Packaged validation: L1 39/39 and L2 17/17.

## Read-only preflight

- Binary present in `smid-test`; no model artifact required.
- Zero active instances, zero Smid-labelled instances, and zero account
  volumes.
- Two compatible H100 offers; cheapest `$0.1356/hr`.
- Two compatible L4 offers; cheapest `$0.2689/hr`.
- Projected full-wall spend `$0.13`; effective hard cap `$3.00`.
- No GPU instance was provisioned.
