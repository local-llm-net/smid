# batched-megakernel-confidence-matrix
kind: iteration   agent: root   ts: 2026-08-01T23:09:46Z
files: [crates/smid-component-tests/src/l1.rs:2757,crates/smid-cli/src/main.rs:1166]

## Change

Extended the confidence product from batch-one decode to a six-family by three-request-count continuous-batch matrix. The runner now compiles each production topology once, alternates the split and full-megakernel arms at batch sizes 1, 2, 4, and 8, retains independent request KV caches, and reports tokens per second from request-token throughput.

Added a versioned 18-case batch matrix to confidence JSON and telemetry analysis. Each cell enforces numerical parity, paired sample stability, GPU/SKU identity, and physical launch counts: the split arm must issue two fused launches per decode step and the request-grid megakernel exactly one, independent of batch size. Reliable keep-baseline results are valid batch policies; missing, noisy, malformed, or divergent cells fail enforcement. Updated campaign and compilation guidance accordingly.

## Verify

- `cargo test --workspace --locked`: pass across all unit, integration, and doc tests.
- CLI confidence analysis: 11/11 pass, including complete family/size coverage and physical-launch rejection.
- Component tests: 25 pass, 4 diagnostic-only ignored; invalid batch campaign sizes fail before CUDA provisioning.
- CUDA codegen: 88 pass, 1 diagnostic-only ignored.
- Runtime: 110/110 pass.
- `cargo clippy --workspace --all-targets --locked -- -D warnings`: pass.
- `cargo fmt --all -- --check` and `git diff --check`: pass.
- Paid GPU spend: $0.00; no instance or volume provisioned.

## Next

Commit and push the batch confidence runner. Build and upload one portable binary from the exact pushed source, pin it in the campaign, then perform a read-only H100/L4 artifact/budget/offer preflight before authorizing the combined silicon batch.
