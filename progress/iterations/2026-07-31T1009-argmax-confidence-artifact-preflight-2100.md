# argmax-confidence-artifact-preflight
kind: iteration   agent: dipankar   ts: 2026-07-31T10:09:24Z
files: [campaigns/megakernel-confidence.yaml:1]

## Outcome

Pinned the next H100/L4 confidence batch to the pushed warp-first ArgMax source
and a validated portable binary in the scoped Smid bucket.

## Artifact

- Source: `4efcd48087bd785309eba93550dcad8d9b5e6564`.
- Object key:
  `artifacts/smid-binary/7f/7fadcf6aa44dd81613524d3281c9508f1ee85deca357ffb13fc99f6a4fcb461d`.
- Size: 32,489,736 bytes.
- SHA-256:
  `9bc27b1f2cec855246954a9b714ea24de85d2b1a141a4f05041ea3dc2d2d1a13`.
- Maximum required glibc symbol: `GLIBC_2.30`.
- Packaged reference validation: L1 39/39 and L2 17/17.

## Read-only preflight

- Binary artifact present in `smid-test`; no model artifact required.
- No Smid-labelled instance and no account volume.
- Two compatible H100 spot offers; cheapest `$1.0681/hr`.
- Two compatible L4 spot offers; cheapest `$0.2689/hr`.
- Projected full-wall batch spend `$0.45`; selected-plan hard cap `$3.00`.
- No GPU instance was provisioned.
