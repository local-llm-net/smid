# vast-onstart-envelope
kind: iteration   agent: codex   ts: 2026-08-03T14:35:25Z
git_sha: 8b278f9a1cf038ec8c1658ec3a6d0cc67aac89f8
files: [crates/smid-cli/src/vastai_provider.rs,crates/smid-cli/src/main.rs,crates/smid-cli/src/orchestrate_smoke.rs,crates/vastai-client/src/client.rs]

## Change

- Retried the confidence batch on preflighted replacement offers after quarantining the first failed H100 and L4 hosts.
- Added a gzip+base64 onstart envelope using Vast's documented workaround and a local hard guard against payloads above 16 KiB.
- Both campaign and smoke factories now return fallible, size-checked payloads before any provider contract is created.
- Preserved Vast `actual_status` and `status_msg`; readiness and dead-host decisions now use the best provider lifecycle state instead of only `cur_state`.

## Why

- H100 run `9f17d60f-3607-403d-ab4c-d0e7609faf69` on offer `34930664` and L4 run `b07331ee-f3e7-4fe4-b1d0-544c2223e8c0` on offer `36579966` both missed the first pre-apt beacon. Neither produced a capture or onstart log.
- Both replacement instances were terminated at the five-minute startup guard. Spend was $0.2073 on H100 and $0.0286 on L4, $0.2359 total.
- Four independent hosts across H100 and L4 now share the same provider-startup symptom, so no further GPU retry is justified until the launch envelope is hardened.
- Vast's current create-instance documentation limits inline onstart commands to 16 KiB and recommends gzip+base64 for longer scripts: https://docs.vast.ai/cli/hello-world
- The confidence script is already about 12.1 KiB with placeholder URLs and credentials. Always compacting it leaves deterministic headroom for real presigned URLs and future model-family coverage. This removes one high-risk launch variable but does not claim the provider failures were conclusively caused by truncation.

## Verify

- A regression decodes and gunzips an oversized payload and proves byte-for-byte equality with the original script.
- A production-confidence regression proves the compacted payload is smaller than the raw script and below the Vast limit.
- `cargo test --workspace --no-fail-fast`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- All checks pass.

## Next

- Push the compact launch envelope and richer lifecycle diagnostics.
- Rebuild and pin the portable binary, but do not immediately rent another two-SKU batch.
- First use a single cheapest L4 startup canary with the compacted onstart and expanded offer quarantine. Only after its pre-apt beacon succeeds should the H100 plus L4 confidence matrix resume.
