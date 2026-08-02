# confidence-v2-failure-retention
kind: iteration   agent: root   ts: 2026-08-02T09:39:07Z
files: [crates/smid-component-tests/src/l1.rs:2006,crates/smid-cli/src/main.rs:740]

## Change

Made the paid confidence phase failure-tolerant at the independent-cell boundary. Decode-megakernel compilation, execution, numerical parity, and launch-contract errors are now retained per family and per batch size while later cells continue. Exact-prefill and packed BF16 GEMV likewise continue across their two shapes and four topologies. The outer command continues through every experiment family, writes and optionally uploads the complete partial result, and only then returns a non-zero status.

Introduced `smid.confidence-batch.v2` with a top-level GPU identity, optional legacy Qwen compatibility case, successful typed reports, and structured experiment failures. Telemetry accepts historical v1 documents, assesses v2 without requiring the legacy case, and explicitly rejects retained failures with experiment/topology/batch/error context rather than treating them as absent samples.

## Verify

- Full `cargo test --workspace --locked`: pass across all unit, integration, and doc tests; CLI 61/61, component tests 26 pass with 4 diagnostics ignored, CUDA codegen 88 pass with 1 diagnostic ignored, runtime 110/110.
- `cargo clippy --workspace --all-targets --locked -- -D warnings`: pass.
- `cargo fmt --all -- --check` and `git diff --check`: pass.
- Injected non-GPU end-to-end confidence run intentionally exited 1 only after writing `/tmp/smid-confidence-cell-failure-retention.json`.
- The resulting v2 document retained exactly 31 independent failures: 6 batch-one model families, 18 family × batch-2/4/8 cells, 2 exact-prefill shapes, 4 packed-GEMV topologies, and 1 greedy-prefill boundary. Shape/topology labels were preserved.
- Analyzer regressions cover v1 compatibility, v2 without a legacy case, nested cell failures, and top-level experiment failures.
- Paid GPU spend: $0.00; no Vast instance or volume provisioned.

## Next

Commit and push failure-retaining confidence schema v2. Rebuild and repin the portable campaign artifact so the next H100/L4 provision cannot lose later measurements after one bad cell, then continue into evidence-driven runtime policy selection.
