# major-family-megakernel-confidence-artifact
kind: iteration   agent: root   ts: 2026-07-31T14:12:49Z
git_sha: 08c28c334a33d65f71b30f0e887b9df8991da2a1
files: [campaigns/megakernel-confidence.yaml,dist/smid]

## Change

Built pushed commit `08c28c334a33d65f71b30f0e887b9df8991da2a1` in the digest-pinned Rust 1.97.1 Bullseye builder, validated the exported artifact, published it content-addressed to the scoped `smid-test` bucket, and repinned `megakernel-confidence` to the exact source/artifact pair. This consolidates the accumulated Qwen 3 Q/K-normalized, Gemma 3 linear-RoPE, and Llama 3 static per-pair-RoPE decode coverage into one campaign artifact.

## Verify

- Portable binary: 32,661,096 bytes; SHA-256 `e315b0eac93120a03bd0b79f92fd407e51170641ed15e3051544211d39949a57`; stripped x86-64 ELF; maximum GLIBC requirement 2.30; `smid 0.1.0`.
- Binary object: `artifacts/smid-binary/d5/d559a6ae091450da2c74c80459723166969e9f6f32882191645659836fc74aad`; repeat upload returned already-present with the exact byte size.
- The artifact itself passed L1 42/42 and L2 17/17 through CPU fallback on this non-GPU host.
- Campaign parser tests 9/9 and the batched confidence onstart test passed.
- Offline dry-run expands exactly two jobs: H100 SXM and L4.
- Read-only preflight found the exact binary, no model requirement, no persistent volumes, zero Smid-labelled active instances, two compatible H100 offers, and two compatible L4 offers.
- One unrelated active Vast instance was observed and left untouched.
- Cheapest observed H100 was $1.0065/hour; cheapest L4 was $0.2015/hour. Projected full-wall spend was $0.40 under the selected-plan hard ceiling of $3.00.
- Paid GPU spend: $0.00; no instance or volume was provisioned.

## Next

Commit and push the exact campaign pin. Keep the two-SKU confidence run queued behind the explicit spend gate, and continue the local performance audit toward the next measurable boundary rather than rebuilding another artifact until a meaningful source batch accumulates.
