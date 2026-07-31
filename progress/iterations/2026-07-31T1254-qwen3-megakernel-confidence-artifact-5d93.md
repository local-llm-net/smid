# qwen3-megakernel-confidence-artifact
kind: iteration   agent: root   ts: 2026-07-31T12:54:51Z
git_sha: 57a537d5eae00ecc0d0f88dea19e0f478015bbde
files: [campaigns/megakernel-confidence.yaml,dist/smid]

## Change

Built pushed commit `57a537d5eae00ecc0d0f88dea19e0f478015bbde` in the digest-pinned Bullseye builder, published the resulting portable binary content-addressed to the scoped `smid-test` bucket, and repinned `megakernel-confidence` to the exact source/artifact pair. The queued decode A/B now exercises Qwen 3 QKV→per-head Q/K RMSNorm→RoPE→attention rather than only the older plain-RoPE graph.

## Verify

- Portable binary: 32,645,064 bytes; SHA-256 `52fef6bcd53d4e432544a9817e7e00b92a3823b1b98bd3f072e62db1a1d60f84`; stripped x86-64 ELF; maximum GLIBC requirement 2.30; `smid 0.1.0`.
- Binary object: `artifacts/smid-binary/c1/c1fb1e4e7279f66868365ba438289c414cb63d3514186439068b343916929a7f`; repeat upload returned already-present with the exact byte size.
- The artifact itself passed L1 40/40 and L2 17/17 through CPU fallback on this non-GPU host.
- Offline dry-run expands exactly two jobs: H100 SXM and L4.
- Read-only preflight found the exact binary, no model requirement, zero active Vast instances, zero smid-labelled instances, zero account volumes, one compatible H100 offer, and two compatible L4 offers.
- Cheapest observed H100 was $1.0681/hour; cheapest compatible L4 offer was $0.2689/hour for two GPUs. Projected full-wall spend was $0.45 under the selected-plan hard ceiling of $3.00.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Run the pinned cross-SKU confidence batch only through the explicit spend gate, then let the analyzer decide Qwen 3 megakernel enablement independently per SKU. Continue locally with Gemma 3 linear-RoPE fusion while that silicon batch remains queued.
