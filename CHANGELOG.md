# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- smid-runtime: include `created` on completions, stream chunks (captured once per stream), and models, plus `owned_by: "smid"` on models ([#67](https://github.com/skelf-labs/smid/issues/67)).
- smid-runtime: chat choices carry `"logprobs": null` and stream deltas omit a null role, as the OpenAI schema requires ([#74](https://github.com/skelf-labs/smid/issues/74); [#75](https://github.com/skelf-labs/smid/pull/75), thanks @vashisht-k).
- Ingest rejects `num_key_value_heads` values that are zero, larger than `num_attention_heads` or don't divide it, and a `num_hidden_layers` that doesn't match the checkpoint ([#49](https://github.com/skelf-labs/smid/issues/49); [#76](https://github.com/skelf-labs/smid/pull/76), thanks @atirupati7).

## [0.1.2] - 2026-12-24

### Added

- OpenAI conformance tests: the official openai client against smid-runtime serving a tiny model on CPU, in CI (#70). `tests/openai_conformance` compiles and serves the tiny synthetic Llama with `smid-lab`, checks client behaviour (models, chat with and without streaming, `max_tokens`, `stop`, `seed`, usage, errors) and validates every response body against OpenAI's OpenAPI schema (pinned commit `28ff5a9`). Known gaps are strict xfails: #55, #67, #68, #69 and the new #74. Guide: `docs/development/openai-conformance.md`.
- Documentation site at https://skelf-labs.github.io/smid/, built from `docs/` with MkDocs by `.github/workflows/docs.yml` (`mkdocs build --strict` on every pull request, deployed from `main`; MkDocs and Material hash-pinned in `documentation/requirements-lock.txt`). `documentation/hooks/repo_pages.py` publishes the README as the home page plus `CLAIMS.md`, `CHANGELOG.md` and `CONTRIBUTING.md`, and turns links to repository files outside `docs/` into GitHub links. New page `docs/API.md` explains how to build the Rust API docs with `cargo doc`.
- `CITATION.cff` has `date-released` for v0.1.1 and the documentation site as `url`; the README has a docs badge, links to the site and a "More from Skelf Labs" section, and links the integrations and the contributor track near the top.

## [0.1.1] - 2026-12-24

### Fixed

- `SmidBinaryArchive::ir_module` returns an error instead of panicking when the IR offset and size overflow ([#45](https://github.com/skelf-labs/smid/issues/45); [#57](https://github.com/skelf-labs/smid/pull/57), thanks @jay23606).

### Changed

- Dependencies updated: `minijinja` 2.24.0 → 3.1.0 (#44), and `tokio`, `tracing`, `tracing-subscriber`, `cc`, `aws-config`, `aws-sdk-s3`, `aws-smithy-types` and `chrono` to their latest patch or minor releases (#43). CI uses `actions/checkout` 7.0.1 (#42).
- A "Test report" issue form and a guide to helping test smid on real hardware (#23).

## [0.1.0] - 2026-12-23

First tagged release, as a GitHub release only. Nothing is published to
crates.io; use a git dependency
([#11](https://github.com/skelf-labs/smid/issues/11)).

### Added

- Research libraries for compiling a known LLM deployment into an immutable,
  content-addressed `.smid` bundle: `smid-ir`, `smid-ingest`, `smid-cache`,
  `smid-analysis`, `smid-algorithms`, `smid-selection`, `smid-codegen-cuda`,
  `smid-codegen-cpu`, `smid-runtime`, `smid-eval` and `smid-bench`.
- Exact-by-default selection with fail-closed capability manifests.
- Paired, same-host evaluation contract against pinned vLLM, with retained
  results published in `docs/STATUS.md`. The best retained result is 0.356×
  tuned vLLM on one NVIDIA L4 (Qwen2.5-7B, batch 8), a negative result.
- Policy-gated split-K decode and fused QKV tile paths for low-M batches.
- Optional `ops/` lab (`smid-lab`, `smid-storage`, `smid-orchestrate`,
  `vastai-client`) for paid GPU reproduction campaigns, kept out of the
  default build.
- Component tests that check layers against a CPU reference; the default
  members test on CPU without a GPU.
- `CLAIMS.md`, a ledger linking every number in the README and docs to its run
  journal in git history.
- `CITATION.cff`, `CODE_OF_CONDUCT.md`, issue forms, a pull request template,
  and a "Where to start" section in `CONTRIBUTING.md`.
- README sections: headline result with receipt, "Try it on a CPU", "What
  doesn't work yet" and a repo map.

### Changed

- The project moved to the [Skelf Labs](https://github.com/skelf-labs)
  organisation. Repository, homepage and badge links point at
  `github.com/skelf-labs/smid`; workspace `authors` is now "Skelf Labs
  contributors".
- Security reports go through GitHub private vulnerability reporting only.
- Dependabot now sends grouped monthly updates for Cargo, Docker and GitHub
  Actions.

[Unreleased]: https://github.com/skelf-labs/smid/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/skelf-labs/smid/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/skelf-labs/smid/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/skelf-labs/smid/releases/tag/v0.1.0
