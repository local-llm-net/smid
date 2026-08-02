# batched-megakernel-confidence-artifact
kind: iteration   agent: root   ts: 2026-08-02T09:20:49Z
git_sha: 35d36f97ef032edb7f017dfd4d2f988776281644
files: [campaigns/megakernel-confidence.yaml:28]

## Change

Built and published the portable confidence binary from exact pushed source `35d36f97ef032edb7f017dfd4d2f988776281644`, then repinned `megakernel-confidence` to the scoped content-addressed object. The H100/L4 jobs now collect batch-one and six-family × batch-2/4/8 continuous-decode evidence in the same provision as strict correctness, exact-prefill tiling, packed BF16 GEMV, and indexed greedy-prefill telemetry.

## Verify

- Portable binary: 32,931,240 bytes; SHA-256 `4fe41f689a5e0d515e1fc01332ad285ad894c361572c9ad8849de0dca3e47812`; stripped x86-64 ELF; BuildID `31a6f406b4cd3e650167b0ff0fb9d2869814d810`; maximum GLIBC requirement 2.30; `smid 0.1.0`.
- Scoped binary object: `artifacts/smid-binary/6f/6febd60074842718ad2116804729b884bd688047213be84e3a57154810c3f4e9`; upload completed at the exact 32,931,240-byte size.
- Exported artifact passed packaged L1 44/44 and L2 real-family 17/17 through CPU fallback on this non-GPU host.
- Campaign dry run expands exactly two jobs: H100 SXM 80 GB and L4 24 GB.
- Read-only preflight passed: binary present, no model required, 0 active instances, 0 smid-labelled instances, 0 volumes, 3 compatible H100 offers (cheapest $1.0022/hr), and 2 compatible L4 offers (cheapest $0.2681/hr).
- Projected full-wall spend is $0.42 under the selected-plan hard ceiling of $3.00 and the campaign's $20 session guard.
- Paid GPU spend: $0.00; preflight did not provision an instance or volume.

## Next

Commit and push the exact batch-confidence artifact pin. Preserve the read-only gate until the combined silicon batch is deliberately launched, then use its 18-cell per-SKU matrix to select one-launch versus split decode by family and batch tier.
