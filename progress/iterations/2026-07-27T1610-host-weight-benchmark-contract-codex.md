# host-weight-benchmark-contract
kind: iteration   agent: codex   ts: 2026-07-27T16:10:17Z
git_sha: c6cab1b
files: [crates/smid-cli/src/main.rs, docs/development/vastai-workflow.md]

## Change

Add the optional positive-integer `SMID_MAX_HOST_WEIGHT_BYTES` benchmark
contract. Once the CUDA server is release-ready and before any measurement or
baseline launch, `smid bench` now fails closed if `/health.host_weight_bytes`
is missing, malformed, or above the configured ceiling. Failure also kills and
reaps the Smid child so GPU memory is released.

Document the Qwen2.5-7B-Instruct irreducible 2,179,989,504-byte F32 embedding
table so campaign ceilings remain strict without incorrectly requiring zero
host residency.

## Verify

- Focused `smid-cli` benchmark configuration tests: 9/9 passed.
- Full workspace tests passed, including 100/100 runtime tests; the existing
  component diagnostic remains the only ignored test.
- Workspace clippy with `-D warnings`, formatting, and diff checks passed.
- Unit coverage proves below-ceiling success plus fail-closed behavior for an
  exceeded ceiling, missing telemetry, and a non-integer value.

## Next

Pin a 2,250,000,000-byte ceiling in the refreshed Qwen L4 campaign, publish the
current schema-v9 model/binary pair, and perform a read-only preflight. A paid
L4/H100 launch still requires fresh explicit operator approval.
