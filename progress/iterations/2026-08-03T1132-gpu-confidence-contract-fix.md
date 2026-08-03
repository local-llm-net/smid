# gpu-confidence-contract-fix
kind: iteration   agent: codex   ts: 2026-08-03T11:32:00Z
git_sha: 13c8b0d13a934cc6d13f4dbdc23a2f3b6d33fd9a
files: [crates/smid-cli/src/main.rs,crates/smid-component-tests/src/l1.rs,crates/smid-storage/src/failure.rs]

## Change

- Ran the first paid physical-dispatch confidence batch on H100 SXM and L4.
- Corrected the L1 verification contract so `FusedRopeAttention` is not treated as a weighted BF16 matmul, and moved explicit BF16AB WMMA cases from M=1 (the intentional GEMV tier) to M=2.
- Failure captures now preserve case names and verifier errors, retain a canonical first reproducer, and upload every reproducer to a stable indexed key without overwriting.

## Why

- H100 run `bdc9bfc1-5333-4a3c-827d-4738182fd0fa` and L4 run `bf76c39f-3118-4b01-b5c5-fd4a76498023` both reached 41/44 L1 cases with the same three strict-contract failures.
- Identical source, PTX, and reproducer hashes across the two architectures ruled out a Hopper-specific code-generation defect.
- One failure came from demanding a nonexistent BF16 weight path for zero weighted matmuls. The other two demanded WMMA for M=1 although runtime policy deliberately selects GEMV for single-row decode.
- Total paid spend was $0.1619: $0.1220 on H100 and $0.0399 on L4.
- The initially uploaded native binary was rejected before spend because it required GLIBC 2.39. The pinned Bullseye builder produced a campaign-compatible binary with maximum GLIBC 2.30.

## Verify

- `cargo test --workspace --no-fail-fast`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- All checks pass. Targeted storage tests also prove indexed reproducers do not overwrite and the legacy capture schema still deserializes.

## Next

- Push the corrected verifier contract and failure evidence schema.
- Rebuild and upload the portable Bullseye binary pinned to that commit.
- Re-run the H100 plus L4 confidence batch together, then enforce the cross-SKU physical-dispatch confidence policy or use the next shared failure as the next implementation batch.
