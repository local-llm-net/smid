# confidence-v2-portable-artifact
kind: iteration   agent: root   ts: 2026-08-02T10:38:38Z
files: [campaigns/megakernel-confidence.yaml:28]

## Change

Rebuilt the portable Linux binary from exact pushed source `fa6f6a6e2f09d5f6b9ef0a8014c6817433e07fac`, validated failure-retaining confidence schema v2 in the packaged artifact, uploaded it to the SMID object-store bucket, and repinned the H100/L4 megakernel confidence campaign to the immutable content-addressed key.

## Verify

- Binary: 32,945,064 bytes; SHA256 `52a640589d0831ba309caec6d254aac11037744164eaeeb07f5d9cbe31ca3576`; ELF BuildID `8a794c0a859621f0ca00b430922b646081e8dbf3`; maximum required glibc `2.30`.
- Packaged L1 kernel suite: 44/44 pass on CPU fallback.
- Packaged L2 fingerprint suite: 17/17 pass.
- Packaged no-CUDA confidence smoke wrote a valid `smid.confidence-batch.v2` document before exiting non-zero and retained all 31 expected failures: 6 decode families, 18 batched family cells, 2 exact-prefill shapes, 4 packed-GEMV topologies, and 1 greedy-prefill experiment.
- Uploaded key: `artifacts/smid-binary/3d/3d00f1103c8535f2a2308ad69355769ea09d0396984c88246684ef5e6d7a70c9`.
- Offline dry-run expanded to exactly H100 SXM 80GB and L4 24GB.
- Read-only preflight passed: binary present; 0 SMID-labelled active instances; no persistent volume configured; 2 compatible offers per GPU class; projected full-wall spend $0.39; selected-plan ceiling $3.00; campaign ceiling $20.00.
- Paid GPU spend: $0.00; no instance or volume provisioned.

## Next

Run the pinned two-SKU silicon confidence batch only through the explicit spend gate, ingest its complete per-cell evidence, and use statistically supported wins to implement evidence-driven runtime policy selection across model family, batch size, and GPU SKU.
