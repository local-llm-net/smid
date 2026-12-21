# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

No versions have been tagged yet. The current state of the repository:

### Added

- Research libraries for compiling a known LLM deployment into an immutable,
  content-addressed `.smid` bundle: `smid-ir`, `smid-ingest`, `smid-cache`,
  `smid-analysis`, `smid-algorithms`, `smid-selection`, `smid-codegen-cuda`,
  `smid-codegen-cpu`, `smid-runtime`, `smid-eval` and `smid-bench`.
- Exact-by-default selection with fail-closed capability manifests.
- Paired, same-host evaluation contract against pinned vLLM, with retained
  results published in `docs/STATUS.md`.
- Policy-gated split-K decode and fused QKV tile paths for low-M batches.
- Optional `ops/` lab (`smid-lab`, `smid-storage`, `smid-orchestrate`,
  `vastai-client`) for paid GPU reproduction campaigns, kept out of the
  default build.
- Component tests that check layers against a CPU reference; the default
  members test on CPU without a GPU.

[Unreleased]: https://github.com/local-llm-net/smid/commits/main
