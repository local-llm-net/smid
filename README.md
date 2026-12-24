<p align="center">
  <img src="docs/assets/logo.svg" alt="smid" width="120" height="120">
</p>

<h1 align="center">smid</h1>

<p align="center">
  <strong>Compile one known LLM deployment into a sealed, checkable bundle, and measure it honestly against vLLM.</strong>
</p>

<p align="center">
  <a href="https://github.com/skelf-labs/smid/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/skelf-labs/smid/ci.yml?branch=main&style=flat-square&logo=github" alt="CI"></a>
  <a href="https://skelf-labs.github.io/smid/"><img src="https://github.com/skelf-labs/smid/actions/workflows/docs.yml/badge.svg" alt="docs"></a>
  <a href="https://github.com/skelf-labs/smid/releases/latest"><img src="https://img.shields.io/github/v/release/skelf-labs/smid?style=flat-square" alt="Latest release"></a>
  <a href="https://securityscorecards.dev/viewer/?uri=github.com/skelf-labs/smid"><img src="https://img.shields.io/ossf-scorecard/github.com/skelf-labs/smid?style=flat-square&label=scorecard" alt="OpenSSF Scorecard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://skelf-labs.github.io/smid/"><b>Docs</b></a> •
  <a href="https://skelf-labs.github.io/smid/STATUS/">Evidence</a> •
  <a href="CLAIMS.md">Claims</a> •
  <a href="https://github.com/skelf-labs/smid/issues">Issues</a> •
  <a href="https://github.com/skelf-labs/smid/discussions">Discussions</a> •
  <a href="https://github.com/skelf-labs">Skelf Labs</a>
</p>

**Integrations:** Safetensors checkpoints in · OpenAI-compatible serving out, [tested with the official `openai` client](docs/development/openai-conformance.md) on CPU in CI · measured against pinned, tuned vLLM; GGUF ingest is open as [#72](https://github.com/skelf-labs/smid/issues/72). **Contribute:** [LLM inference engineer track](https://github.com/orgs/skelf-labs/discussions/19) · [good first issues](https://github.com/skelf-labs/smid/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) · [all tracks](https://github.com/orgs/skelf-labs/discussions/26)

---

## Headline result

On one NVIDIA L4 with Qwen2.5-7B-Instruct and the `throughput-batch-8`
workload, the best retained exact smid bundle reaches **0.356×** the throughput
of pinned, tuned vLLM 0.25.1 at matched quality (36.09 vs 101.37 tok/s, MMLU
sentinel 100 / 100). That is a negative result: it falsifies the project's
original ≥1.7× gate, and it is published as such.
Receipt: run journal
[`750386cc`](https://github.com/skelf-labs/smid/blob/2044e41/progress/runs/2026-08-12T1045-750386cc-25a4-474b-9005-fa9fa22bee61.md)
and the three-sample median in
[`splitk-policy-graduation`](https://github.com/skelf-labs/smid/blob/2044e41/progress/iterations/2026-08-14T0040-splitk-policy-graduation.md)
(both in git history at `2044e41`); every number is listed in
[CLAIMS.md](CLAIMS.md). The GPU runs needed a rented L4, so they cannot be
re-run on a CPU; the CPU unit tests can.

**Opinionated research libraries** for compiling a *known* LLM deployment —
pinned checkpoint, workload envelope, and GPU target — into an immutable
`.smid` bundle under an **exact-quality** contract.

Smid is **not** a commercial inference engine and **not** a drop-in vLLM
replacement. General runtimes already own serving. What this repository
offers the ecosystem is a set of **defensible opinions** and the crates that
embody them.

Retained paired evidence (from [docs/STATUS.md](docs/STATUS.md); same host,
exact-quality protocol):

| Measurement | Smid | vLLM | Ratio | Quality |
|---|---:|---:|---:|---:|
| batch 1 exact | 15.93 tok/s | 17.43 tok/s | 0.914× | matched |
| batch 8 split-K=8 median | 36.09 tok/s | ~101.4 tok/s | **0.356×** | 100 / 100 |
| policy run | 33.57 tok/s | 101.47 tok/s | 0.331× | 100 / 100 |

**Code is cheap. Opinions are not.**  
→ [Why this exists](docs/ECOSYSTEM.md) · [Research goals](docs/GOALS.md) ·
[Evidence](docs/STATUS.md)

![cargo test --lib on CPU: unit tests for all twelve default-member crates pass, 432 passed, 0 failed, 7 ignored](docs/images/cargo-test.png)

<sub>Real `cargo test --lib` output from a local CPU run, filtered with the `grep`/`sed` shown in the prompt; the second command sums the per-crate results of another run. No GPU required.</sub>

## Positioning

| Smid is | Smid is not |
|---|---|
| Libraries for AOT specialization of *stable* deployments | A faster general-purpose serving stack |
| Exact-by-default selection and fail-closed archives | A quantization / approx product |
| Paired, same-host evaluation contracts | Microbenchmark marketing |
| A public negative result on one narrow gate | A stealth commercial relaunch |
| Optional `ops/` lab for paid reproduction | Managed inference or vendor lock-in theater |

If you want max tokens per dollar on a changing model zoo, use vLLM, SGLang,
TensorRT-LLM, or a platform. If you want inspectable offline specialization
with exactness and auditability as first-class constraints, these crates are
the surface.

## Opinions

1. **Exactness is an axis, not a vibe.** Changing tokens is a different claim;
   approximation needs an explicit budget.
2. **Specialize offline when the deployment is known.** Fixed weights, shapes,
   and a GPU SKU justify analysis and codegen ahead of serve time.
3. **Artifacts must be auditable.** Content-addressed `.smid` bundles and
   fail-closed capability manifests beat mutable directories.
4. **Attribute before inventing kernels.** Name ≥90% of end-to-end time; refuse
   work whose optimistic bound cannot move the gap.
5. **Negative results are part of the API.** Retained ratios stay public.

Full write-up: [docs/ECOSYSTEM.md](docs/ECOSYSTEM.md).

## Crates (default build)

```text
checkpoint ──► smid-ingest ──► smid-ir
                                  │
                    smid-analysis ┤
                  smid-algorithms ┼──► smid-selection ──► smid-codegen-cuda
                                  │                           │
                                  └───────────────────────────┴──► .smid
                                                                      │
                                              smid-runtime ◄──────────┘
                                              smid-eval / smid-bench
```

| Crate | Role |
|---|---|
| `smid-ir` | Typed IR and immutable `.smid` archive schema |
| `smid-ingest` | Safetensors → normalized IR |
| `smid-cache` | Content-addressed cache (sled index + `BlobStore` trait) |
| `smid-analysis` / `smid-algorithms` / `smid-selection` | Evidence and exact-only selection |
| `smid-codegen-cuda` / `smid-codegen-cpu` | Target payloads |
| `smid-runtime` | Load, schedule, OpenAI-compatible serve |
| `smid-eval` | Quality checks, component tags, replayable mismatch evidence |
| `smid-bench` | Paired throughput / quality harness pieces |
| `smid-component-tests` | Layer verifiers against a CPU reference |

```bash
cargo check    # libraries only (default-members)
cargo test
```

The default-member unit tests run on CPU; no GPU is required (seven
diagnostic CUDA-source emitters are `#[ignore]`d). The screenshot at the top
of this README is a local run: 432 passed, 0 failed, 7 ignored.

## Optional lab (`ops/`)

Paid GPU campaigns, object storage, and provider clients live under `ops/` so
they do **not** define the ecosystem API. They remain workspace members but
are excluded from `default-members`.

```bash
cargo check -p smid-lab
cargo run -p smid-lab -- --help
```

![smid-lab --help output listing its subcommands, including ingest, analyze, select, compile, serve, bench, eval, orchestrate and replay](docs/images/smid-lab-help.png)

Details: [ops/README.md](ops/README.md).

## Try it on a CPU

No GPU, CUDA toolkit or model file is needed for the libraries and their tests:

```bash
git clone https://github.com/skelf-labs/smid.git && cd smid
cargo test        # rustup installs the pinned toolchain (rust-toolchain.toml) on first run
```

On a 24-core machine the first build and test run took about 3 minutes. The
unit tests (`cargo test --lib`) report 432 passed, 0 failed, 7 ignored, as in
the screenshot above; the 7 ignored tests need CUDA.

## What doesn't work yet

- **smid is slower than vLLM.** The best retained ratio is 0.356× tuned vLLM on
  the one protocol it was built for (L4, Qwen2.5-7B, batch 8). About a 4.8× gap
  to the old 1.7× gate is unexplained; see the open questions in
  [docs/STATUS.md](docs/STATUS.md).
- **One model, one GPU.** The retained evidence covers Qwen2.5-7B-Instruct on
  an NVIDIA L4 only. Nothing else has paired evidence.
- **Safetensors only.** `smid-ingest` returns "not yet implemented" for GGUF
  and PyTorch checkpoints (`crates/smid-ingest/src/pipeline.rs`), although the
  crate description mentions GGUF.
- **Two eval suites are stubs.** `run_hellaswag` and `run_gsm8k` in
  `crates/smid-eval/src/suites.rs` return `Ok(0.0)` rather than an error
  ([#13](https://github.com/skelf-labs/smid/issues/13)).
- **GPU evidence cannot be re-run from a CPU.** The paired numbers came from
  rented L4 hosts through the optional `ops/` lab, and the run journals now live
  in git history rather than the working tree
  ([progress/README.md](progress/README.md)).
- **No crates on crates.io and no stable API.** Use a git dependency; the
  `.smid` schema may still change
  ([#11](https://github.com/skelf-labs/smid/issues/11)).
- The workspace declares `rust-version = "1.79"`, but only the pinned 1.97.1
  toolchain is tested.

## Repo map

| Path | What it is |
|---|---|
| `crates/` | The research libraries (the default build): IR, ingest, cache, analysis, algorithms, selection, CPU and CUDA codegen, runtime, eval, bench, component tests |
| `ops/` | Optional lab, excluded from the default build: `smid-lab` CLI, campaign orchestration, object storage, vast.ai client, `xtask`, campaign YAML |
| `docs/` | Positioning, goals, status and evidence, architecture, evaluation contract, ADRs |
| `docs/assets/`, `docs/images/` | Logo and README screenshots |
| `progress/` | Pointer to the run and iteration journals archived in git history |
| `scripts/` | Tiny synthetic checkpoint generator, HF reference dumps, progress tooling |
| `CLAIMS.md` | Every number in the README and docs, with its evidence file |
| `Dockerfile.build` | Builds the Linux `smid-lab` binary used on rented GPU hosts |

## Documentation

The documentation site is **[skelf-labs.github.io/smid](https://skelf-labs.github.io/smid/)**,
built from [`docs/`](docs) with MkDocs (configuration in
[`documentation/`](documentation)). The same pages, in the repository:

| Doc | Contents |
|---|---|
| [ECOSYSTEM](docs/ECOSYSTEM.md) | Positioning and reusable surface |
| [GOALS](docs/GOALS.md) | Research questions and non-goals |
| [STATUS](docs/STATUS.md) | Retained evidence and open questions |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | Pipeline and crate ownership |
| [EVALUATION](docs/EVALUATION.md) | Paired exact measurement contract |
| [OPTIMIZATION](docs/OPTIMIZATION.md) | Attribution-first method |
| [docs/README](docs/README.md) | Full index |

## License

Copyright 2026 the Skelf Labs contributors. Licensed under the Apache License
2.0; see [LICENSE](LICENSE). Contributing: [CONTRIBUTING.md](CONTRIBUTING.md).
Security reports: [SECURITY.md](SECURITY.md).

## Citing

If you use smid in research, please cite it with [CITATION.cff](CITATION.cff).

## More from Skelf Labs

- [gpuabi](https://github.com/skelf-labs/gpuabi) ([docs](https://skelf-labs.github.io/gpuabi/)): a small, versioned C++ interface between LLM serving front-ends and a GPU-resident inference loop (pre-alpha).
- [gpuemu](https://github.com/skelf-labs/gpuemu) ([docs](https://skelf-labs.github.io/gpuemu/)): a GPU-less correctness oracle that catches silently-wrong deep-learning kernels before production.
- [obuka](https://github.com/skelf-labs/obuka) ([docs](https://skelf-labs.github.io/obuka/)): a communication and precision layer for large-scale training: topology-aware collectives, gradient overlap, unified FP8.
- [numaperf](https://github.com/skelf-labs/numaperf) ([docs](https://skelf-labs.github.io/numaperf/)): a NUMA-first runtime for latency-critical Rust applications.
- Questions, ideas and show-and-tell: [Skelf Labs discussions](https://github.com/orgs/skelf-labs/discussions)

---

<p align="center">
  <sub>A public release from <a href="https://github.com/skelf-labs">Skelf Labs</a>, an open-research AI lab based in Scotland.</sub>
</p>
