# three-change-megakernel-confidence-artifact
kind: iteration   agent: root   ts: 2026-07-31T23:08:36Z
files: [campaigns/megakernel-confidence.yaml,dist/smid]

## Change

Built a fresh portable binary from exact pushed source `17027f7a413a61e863067bfb46a640bc7d00d571`, containing the cache-tiled online-softmax synchronization, architecture-tiered projection microtiles, positive Gemma 2 softcap coverage, and full biased Qwen 2/2.5 decode coverage. Published it content-addressed to the scoped `smid-test` bucket and repinned `megakernel-confidence` to the exact source/artifact pair.

## Verify

- Portable binary: 32,696,072 bytes; SHA-256 `cc03de0e4378ef6beadd38a4edcfaca712733d6f5eea4de2d98a7dabf3b9123b`; stripped x86-64 ELF; BuildID `dda8b048df4bbba664a0fc0ddfa78093062b6bbe`; maximum GLIBC requirement 2.30; `smid 0.1.0`.
- Binary object: `artifacts/smid-binary/16/165d44effd6ffa1416a34ca530f5a059e53f63911c6749fdbec9d6fba854d5ee`; repeat upload returned already-present with the exact byte size.
- The exported artifact passed its packaged L1 suite 44/44 and L2 real-family suite 17/17 through CPU fallback on this non-GPU host.
- Campaign parser tests 9/9 and the confidence onstart contract test passed.
- Offline dry-run expands exactly two jobs: H100 SXM and L4.
- Read-only live preflight found the exact binary, no model requirement, no persistent volumes, zero smid-labelled Vast instances, two compatible H100 offers, and two compatible L4 offers. One unrelated active account instance was left untouched.
- Cheapest observed H100 was $2.0720/hour; cheapest L4 was $0.2689/hour. Projected full-wall spend was $0.78 under the selected-plan hard ceiling of $3.00.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Commit and push the exact campaign pin. Keep provisioning behind the explicit `--confirm-spend` gate; when the paid confidence batch is intentionally launched, require both SKUs to pass all 44 L1 cases, 17 L2 graphs, numerical/launch contracts, and the paired performance stability gates before promoting the megakernel by default.
