# three-change-rope-projection-confidence-artifact
kind: iteration   agent: root   ts: 2026-08-01T00:24:23Z
git_sha: 78a8266f46ac35d19bdd0881bbfb1dfab05ffc06
files: [campaigns/megakernel-confidence.yaml:25,dist/smid]

## Change

Built a fresh portable binary from exact pushed source `78a8266f46ac35d19bdd0881bbfb1dfab05ffc06`, containing the block-shared RoPE table, in-place Q/K rotation, and packed BF16 projection loads. Published it content-addressed to the scoped `smid-test` bucket and repinned `megakernel-confidence` to the exact source/artifact pair.

## Verify

- Portable binary: 32,700,808 bytes; SHA-256 `84ca603d626d1bb9de2b86f6209bfbc9823d6c06a41e941d277318f774df21da`; stripped x86-64 ELF; BuildID `d81ccaeed3d7e468216aed9bc9ce1c059d9d7a9b`; maximum GLIBC requirement 2.30; `smid 0.1.0`.
- Binary object: `artifacts/smid-binary/d1/d187e9dbd33ef51fe2419086afc069df8faccd5b350f7e2629a4f169848e7988`; repeat upload returned already-present with the exact 32,700,808-byte size.
- The exported artifact passed its packaged L1 suite 44/44 and L2 real-family suite 17/17 through CPU fallback on this non-GPU host.
- Campaign parser tests passed 9/9 and the confidence onstart batching contract passed.
- Offline dry-run expands exactly two jobs: H100 SXM and L4.
- Read-only live preflight found the exact binary, no model requirement, zero active Vast instances, zero smid-labelled instances, and zero account volumes. It found three compatible H100 offers and two compatible L4 offers.
- Cheapest observed H100 was $0.9363/hour; cheapest compatible L4 offer was $0.2689/hour for two GPUs. Projected full-wall spend was $0.40 under the selected-plan hard ceiling of $3.00.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Commit and push the exact campaign pin. Keep provisioning behind the explicit `--confirm-spend` gate; the next intentional cross-SKU confidence run must enforce all 44 L1 cases, 17 L2 graphs, numerical A/B tolerances, launch contracts, and paired performance-stability gates before enabling this megakernel policy per SKU. Continue the local implementation loop while that paid batch remains queued.
