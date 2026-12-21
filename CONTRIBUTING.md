# Contributing

Smid is positioned as **opinionated research libraries**, not a commercial
serving product. Read [docs/ECOSYSTEM.md](docs/ECOSYSTEM.md) and
[docs/GOALS.md](docs/GOALS.md) before changing code.

Prefer work that:

- sharpens a defended opinion, or
- clarifies a library boundary others can depend on, or
- improves measurement honesty

over new product surface, provider sprawl, or unmeasured speed claims.

This file covers what is specific to smid. For claiming issues, the
Contributors team, mentorship and the code of conduct, see the
[org-wide contributing guide](https://github.com/local-llm-net/.github/blob/main/CONTRIBUTING.md).

## Dev setup

You need:

- [rustup](https://rustup.rs). `rust-toolchain.toml` pins Rust **1.97.1**
  with `rustfmt` and `clippy`, and rustup installs it the first time you run
  `cargo` in the repo. CI uses the same version.
- A C compiler for native dependencies. Nothing else for the default build.
- No GPU, CUDA toolkit or model file for the default build and tests. The
  CUDA crates compile without the toolkit, and the CUDA-only tests are
  `#[ignore]`d. The paired benchmark results in the README needed an NVIDIA L4.
- Python 3 with `numpy` and `safetensors`, only if you use
  `scripts/gen-tiny-llama.py` to make a tiny synthetic checkpoint.

```bash
git clone https://github.com/local-llm-net/smid.git
cd smid
```

The library commands below took about 3 minutes on a fresh clone the first
time (24 cores; 432 tests pass, 7 CUDA-only tests are ignored), and the lab
commands about 2 minutes more. Later runs take seconds. Expect 15 to 20
minutes from a clean machine, including the toolchain download.

## Libraries (default)

These are the `research libraries` CI job, in CI's order. Run them before you
push:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```

`cargo check` is a quicker type-check while you work.

## Lab packages (optional)

The `optional ops lab` CI job runs the first two commands. Run them if you
touch anything under `ops/`:

```bash
cargo check -p smid-lab -p smid-storage -p smid-orchestrate -p vastai-client -p xtask
cargo test -p smid-storage -p smid-orchestrate -p vastai-client
cargo clippy --workspace --all-targets -- -D warnings
```

Paid provider work requires `--confirm-spend` and follows
[ops/GPU-OPERATIONS.md](ops/GPU-OPERATIONS.md).

## Code map

The default build is the research libraries under `crates/`. The pipeline runs
checkpoint → ingest → IR → analysis and selection → codegen → `.smid` bundle →
runtime ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).

| Path | What lives there | Start here if you want to... |
|---|---|---|
| `crates/smid-ir/` | Typed SSA IR, and the `.smid` archive schema and binary format (`binary.rs`) | work on the bundle format or its fail-closed checks (#19) |
| `crates/smid-ingest/` | Safetensors/GGUF checkpoint → normalized IR (`checkpoint.rs`, `ir_builder.rs`) | support a new checkpoint shape |
| `crates/smid-cache/` | Content-addressed cache: sled index and the `BlobStore` trait | change how artifacts are stored |
| `crates/smid-analysis/` | Weight-structure and sensitivity analysis, error budgets | add an analysis |
| `crates/smid-algorithms/` | The `Algorithm` trait, the catalog, exact-only CPU and cuBLASLt implementations | add or change an algorithm |
| `crates/smid-selection/` | Constrained algorithm selection (greedy optimizer with backtracking) | change how schedules are chosen |
| `crates/smid-codegen-cpu/`, `crates/smid-codegen-cuda/` | Target payload generation (Cranelift/clang intrinsics, CUDA via CUTLASS and nvcc) | work on generated kernels (CUDA needs a GPU to run) |
| `crates/smid-runtime/` | OpenAI-compatible runtime: axum server, scheduler, paged KV cache, sampling | fix serving or sampling (#18) |
| `crates/smid-eval/` | Exactness evals, quality suites (`suites.rs`), component tags, replayable evidence | fix evaluation scoring (#16, #13) |
| `crates/smid-bench/` | Paired benchmark harness: pinned baselines, workloads, reports | change how runs are measured |
| `crates/smid-component-tests/` | L0/L1/L2 kernel verifiers against a CPU reference | add a correctness check for a component |
| `ops/` | Optional lab: `smid-lab` CLI, campaign orchestration, object storage, vast.ai client, `xtask` | work on paid GPU campaigns (read `ops/GPU-OPERATIONS.md` first) |
| `docs/` | `ARCHITECTURE`, `ECOSYSTEM`, `GOALS`, `EVALUATION`, `STATUS`, and `adr/` | understand a design decision before changing it |
| `scripts/` | Tiny-checkpoint generator, HF reference dumps, progress tooling | make test inputs |

## Your first change

These are open, unclaimed code tasks that build and test on a CPU. Comment on
the issue to claim it first.

- **#18 `sampling::sample` can return a token that top-k/top-p excluded.**
  Start at the categorical step at the end of `sample` in
  `crates/smid-runtime/src/sampling.rs`, and test with
  `cargo test -p smid-runtime`.
- **#16 MMLU `extract_answer` reads the English article "a" as answer A.**
  Start at `extract_answer` in `crates/smid-eval/src/suites.rs`; the existing
  tests are at the bottom of the same file.
- **#13 `run_hellaswag` and `run_gsm8k` return a score of 0.0 instead of an
  error.** Same file, `crates/smid-eval/src/suites.rs`. Make them fail closed
  and update the `hellaswag_gsm8k_stubs` test.
- **#19 Property tests for the `.smid` binary archive.** Start at
  `SmidBinaryArchive::parse` in `crates/smid-ir/src/binary.rs`. `proptest` is
  already a dev-dependency.

The [roadmap board](https://github.com/orgs/local-llm-net/projects/1) has the
rest.

## How to test a change

- Run the three library commands above. Clippy runs with `-D warnings` on all
  targets, so a new warning in a test fails CI.
- While iterating, test one crate: `cargo test -p smid-eval`,
  `cargo test -p smid-runtime`, and so on.
- Put unit tests in the same file's `#[cfg(test)] mod tests`, like the existing
  ones. Default-member tests must not need a GPU or the network.
- If your change affects a measured number, the [review bar](#review-bar)
  below applies: no speed claim without retained paired evidence.

## What a good PR looks like

- One issue per PR, linked with `Fixes #N`.
- A description that says what changed, why, and which commands you ran.
- A test that fails before the change and passes after it, when the change is
  a bug fix.
- Changes that hit the review bar (schema, exactness semantics, evaluation
  protocol, lab code moving into default members) are called out at the top
  of the description.

## Review bar

These need explicit review:

- `.smid` archive schema or capability manifests
- exact / approximation semantics
- evaluation protocol changes
- moving lab / provider code into default members (requires an ADR)

New approximate algorithms require a declared quality budget. Do not claim
Smid is faster than a baseline without retained paired evidence
([EVALUATION](docs/EVALUATION.md)).

## Everything else

Claiming issues, becoming a member of the Contributors team, mentorship,
design discussions and the code of conduct are covered in the
[org-wide contributing guide](https://github.com/local-llm-net/.github/blob/main/CONTRIBUTING.md).

## Releasing

1. Add the changes under a new `## [X.Y.Z] - YYYY-MM-DD` heading in
   [CHANGELOG.md](CHANGELOG.md) (move them out of `[Unreleased]`).
2. Tag the commit `vX.Y.Z` and push the tag: `git tag vX.Y.Z && git push origin vX.Y.Z`.
3. The release workflow creates the GitHub Release with that changelog section
   as its notes. It fails if the section is missing.

## Security

Please don't report security vulnerabilities in a public issue. Use this repository's **Security** tab and choose **Report a vulnerability** to send a private report. [SECURITY.md](SECURITY.md) lists what to include.
