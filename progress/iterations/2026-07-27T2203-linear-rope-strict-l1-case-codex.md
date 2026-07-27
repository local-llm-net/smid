# linear-rope-strict-l1-case
kind: iteration   agent: codex   ts: 2026-07-27T22:03:40Z
git_sha: 815ea85
files: [crates/smid-cli/src/main.rs, crates/smid-component-tests/src/l1.rs, crates/smid-component-tests/src/reference.rs]

## Change

Extend the fixed paid L1 matrix from 23 to 24 cases with Gemma 3
full-attention linear RoPE: two heads, head dimension eight, absolute position
37, theta 1,000,000, and factor eight. Add an independent split-half linear
RoPE reference so the verifier compares device output against the actual
scaled-frequency contract rather than the runtime itself.

## Verify

- Focused linear/general RoPE component coverage passed 5/5 on CPU fallback.
- The L1 matrix contract test proves the linear case is present.
- Full workspace tests passed, including 29/29 ingest and 101/101 runtime
  tests; the existing component diagnostic remains the only ignored test.
- Workspace clippy with `-D warnings`, formatting, and diff checks passed.

## Next

Commit and push, then rebuild/publish/pin the release whose strict CUDA L1
matrix genuinely exercises schema-v10 linear RoPE.
