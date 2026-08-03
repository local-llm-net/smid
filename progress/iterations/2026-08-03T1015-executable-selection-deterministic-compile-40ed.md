# executable-selection-deterministic-compile
kind: iteration   agent: codex   ts: 2026-08-03T10:15:38Z
files: [/tmp/smid-executable-selection-contract.md]

# Executable selection and deterministic compile

## Outcome

- Audited compiler selection through artifact emission and runtime dispatch. Confirmed that cuBLASLt and tile records were planning-only: selection results were discarded while the runtime executed Smid custom CUDA kernels.
- Added target-derived CUDA applicability via `Context::cuda(sm, has_cublaslt)` instead of treating every compilation as H100. Tensor-core and FP8 capability now follow the requested SM.
- cuBLASLt rejects contexts without an executable artifact/runtime lowering. Compiler selection now fails with exact algorithm names and node IDs if any non-lowered backend is chosen, and logs a histogram of the executable exact choices.
- Relabeled cuBLASLt/tile helpers as planning candidates rather than active runtime integration.

## Compile throughput

- Exact production compilation now skips weight-structure scans because those results cannot change exact code generation. Scans remain available only while explicitly evaluating experimental approximation candidates and retain the one-million-element safety bound.
- Real SmolLM2-135M A100 compile improved from approximately 30.5 seconds to 0.509 seconds (about 60x) on the same local checkpoint and output path class.
- The validated real selection contained 484 executable choices: 211 exact matmuls, 120 elementwise, 61 norms, 60 RoPE, 30 attention, one gather, and one reduce.
- Fixed tile lookup telemetry denominator to report total MatMul nodes rather than the intentionally empty constant-folding weight map.

## Deterministic content addressing

- A/B compilation exposed identical archives receiving different hashes because quality fingerprint JSON used randomized `HashMap` iteration order.
- Replaced the embedded expected-output map with a `BTreeMap`; deserialization compatibility is unchanged while serialization is key-sorted.
- Two independent clean SmolLM2 builds are now byte-identical with SHA256 `c5a25c7f47381d9ec0db9132066a51faa839bcc5081fd2660ed8cf7c895fcc34`.
- Removed only ignored local validation builds after comparison; the cached checkpoint remains intact.

## Validation

- Added cuBLASLt no-lowering, executable-selection, exact-scan policy, and fingerprint insertion-order tests.
- CLI suite increased to 72 unit tests; algorithm suite increased to 19.
- Full workspace check, test, strict clippy, formatting, and diff gates pass.
- No remote storage write, GPU provision, or GPU spend occurred in this iteration.
