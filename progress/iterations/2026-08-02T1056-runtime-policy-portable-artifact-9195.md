# runtime-policy-portable-artifact
kind: iteration   agent: root   ts: 2026-08-02T10:56:57Z
files: [campaigns/megakernel-confidence.yaml:28]

## Change

Built the portable Linux artifact from exact pushed source `3650237d391a5561647f86bc60f1aa90d2e73f5d`, validated its packaged surface and component suites, uploaded it to the SMID bucket, and repinned the H100/L4 megakernel confidence campaign to its immutable content-addressed key.

## Verify

- Binary: 33,129,864 bytes; SHA256 `3a573c62897158f69baf74fdcc74a9996e17049704511c3e746b27364b2a5fb4`; ELF BuildID `ddd350781edca20e9cf784586fed744d15c6a2e3`; maximum required glibc `2.30`.
- Packaged CLI exposes `telemetry confidence --policy-output`.
- Packaged L1 kernel suite: 44/44 pass on CPU fallback.
- Packaged L2 fingerprint suite: 17/17 pass.
- Uploaded key: `artifacts/smid-binary/9a/9a5a7da1310c6877886811428a457c0c34dc4e1a671ab0b43b3f1c666dff738b`.
- Offline dry-run expands to exactly H100 SXM 80GB and L4 24GB.
- Read-only preflight passed: binary present; 0 SMID-labelled active instances; no persistent volume configured; 3 H100 and 2 L4 compatible offers; projected full-wall spend $0.39; selected-plan ceiling $3.00; campaign ceiling $20.00.
- Paid GPU spend: $0.00; no instance or volume provisioned.

## Next

Use the pinned two-SKU silicon batch through the explicit spend gate to populate confidence schema v2, compile its per-cell runtime policy, then consume evidence for exact-prefill, packed-GEMV, and indexed-prefill dispatch while preserving fail-closed baselines.
