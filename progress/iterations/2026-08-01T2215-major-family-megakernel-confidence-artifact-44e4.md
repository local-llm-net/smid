# major-family-megakernel-confidence-artifact
kind: iteration   agent: root   ts: 2026-08-01T22:15:31Z
git_sha: 026379c49d12c2d1937ba1006afcf341a1053f04
files: [campaigns/megakernel-confidence.yaml:1]

## Change

Built and published the portable campaign binary from exact pushed source `026379c49d12c2d1937ba1006afcf341a1053f04`, then repinned `megakernel-confidence` to the scoped content-addressed object. The two architecture jobs now collect six-family decode-megakernel A/B evidence alongside strict L1/L2 correctness, exact-prefill tiling, four-topology packed BF16 GEMV, and indexed greedy-prefill telemetry.

## Verify

- Portable binary: 32,833,512 bytes; SHA-256 `87f206e505a77a3258c1420e9206be7263ded52d0f5f71de6b51cfc4402bef48`; stripped x86-64 ELF; BuildID `57b7ef93b29dfbc95966c504b5772baa362b51b6`; maximum GLIBC requirement 2.30; `smid 0.1.0`.
- Scoped binary object: `artifacts/smid-binary/df/df29ddf26c2c74df63c98e72125bda6df2cedff46d92dad8a5963df09e0803f2`; repeat upload returned already-present with the exact 32,833,512-byte size.
- The exported artifact passed its packaged L1 suite 44/44 and L2 real-family suite 17/17 through CPU fallback on this non-GPU host.
- Campaign parser tests passed 9/9 and the confidence onstart batching contract passed.
- Offline dry-run expands exactly two jobs: H100 SXM and L4.
- Read-only preflight found the exact binary, no model requirement, zero smid-labelled instances, and zero account volumes. One unrelated active account instance was left untouched. It found three compatible H100 offers and two compatible L4 offers.
- Cheapest observed H100 offer was two GPUs at $0.9089/hour; cheapest L4 was one GPU at $0.1356/hour. Projected full-wall spend was $0.35 under the selected-plan hard ceiling of $3.00.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Commit and push the exact six-family artifact pin. The queued H100/L4 campaign is now feature-complete for the current megakernel hypotheses and can answer family-specific promotion questions in one provision per architecture; keep provisioning behind `--confirm-spend` and continue implementing the next performance boundary locally.
