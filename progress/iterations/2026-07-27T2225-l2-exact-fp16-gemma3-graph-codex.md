# l2-exact-fp16-gemma3-graph
kind: iteration   agent: codex   ts: 2026-07-27T22:25:12Z
git_sha: 7b25fd7
files: [crates/smid-eval/src/fingerprint.rs, crates/smid-component-tests/src/l2.rs, crates/smid-cli/src/main.rs, campaigns/l2-real.yaml]

## Change

Align L2 fingerprints with their documented exact-FP16 boundary by hashing
IEEE binary16-canonicalized outputs instead of raw FP32 bytes. Version the
format as v2 and make legacy v1 JSON fail closed when compared across formats.

Extend the fixed paid L2 matrix from 13 to 14 cases with a four-node Gemma 3
global-attention graph: asymmetric Q/K inputs each pass through learned
per-head RMSNorm and factor-8 linear RoPE. Update the campaign description to
reflect the complete current suite instead of its historical three-MatMul
scope.

## Verify

- Fingerprint tests prove sub-FP16 noise is accepted, FP16-visible changes
  diverge, and v1/v2 comparisons fail with an explicit format mismatch.
- The composed Gemma 3 graph validates SSA and both learned gamma tensors.
- The public local command passed all 14/14 L2 graphs through CPU fallback.
- Full workspace tests passed, including 29/29 ingest and 101/101 runtime
  tests; the existing component diagnostic remains the only ignored test.
- Workspace clippy with `-D warnings`, formatting, and diff checks passed.

## Next

Commit and push, then build, upload, and pin a glibc-compatible immutable L2
release. Perform read-only artifact, inventory, offer, and budget preflight;
strict CUDA execution still requires fresh explicit approval.
