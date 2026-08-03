# physical-bf16-gemv-dispatch
kind: iteration   agent: dipankar   ts: 2026-08-03T10:25:25Z
files: [crates/smid-runtime/src/engine.rs:1098,crates/smid-component-tests/src/l1.rs:2158,crates/smid-cli/src/main.rs:1048,crates/smid-runtime/src/server.rs:462]

# Physical BF16 GEMV dispatch evidence

## Outcome

- Fixed a confidence-experiment confounder: fused BF16 dispatch no longer re-reads `SMID_PACKED_BF16_GEMV` after engine construction. The selected scalar or packed variant is frozen alongside kernel registration.
- Added per-engine scalar-load and pair-loaded BF16 GEMV launch counters across standalone, fused epilogue, and fused parallel-QKV paths.
- Exposed both counters through `/health` CUDA launch telemetry.
- Upgraded packed BF16 GEMV confidence telemetry to `smid.packed-bf16-gemv-ab.v2` with four measured-window launch deltas per topology.
- Confidence assessment now rejects missing launches, cross-launches, and fused-QKV fallback before evaluating numerical parity or speedup.

## Validation

- `cargo check --workspace --all-targets`
- `cargo test --workspace --no-fail-fast`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`

All gates passed. The workspace suite includes 72 CLI tests, 114 runtime tests, 88 CUDA-codegen tests (1 diagnostic ignored), and the remaining crate and doc tests.

## Next batch

Run the v2 packed-BF16 confidence matrix from the pinned commit on the approved GPU campaign. Require all four topologies to prove scalar/packed physical dispatch before using timing evidence to update per-SKU runtime policy.
