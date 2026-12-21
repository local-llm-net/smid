# Smid

[![CI](https://github.com/local-llm-net/smid/actions/workflows/ci.yml/badge.svg)](https://github.com/local-llm-net/smid/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/local-llm-net/smid)](LICENSE)

**Docs:** [docs/](https://github.com/local-llm-net/smid/tree/main/docs) ·
**GitHub:** [local-llm-net/smid](https://github.com/local-llm-net/smid) ·
**Website:** [local-llm.net](https://www.local-llm.net) (project site coming soon)

**Opinionated research libraries** for compiling a *known* LLM deployment —
pinned checkpoint, workload envelope, and GPU target — into an immutable
`.smid` bundle under an **exact-quality** contract.

Smid is **not** a commercial inference engine and **not** a drop-in vLLM
replacement. General runtimes already own serving. What this repository
offers the ecosystem is a set of **defensible opinions** and the crates that
embody them.

> Best retained same-host result (Qwen2.5-7B / NVIDIA L4 /
> `throughput-batch-8`): **≈0.356×** pinned tuned vLLM, matched exact quality.  
> That falsifies the old “≥1.7× product gate.” It does not erase the
> measurement discipline or the library boundaries.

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

## Documentation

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

Apache License 2.0. See [LICENSE](LICENSE), [CONTRIBUTING](CONTRIBUTING.md),
and [SECURITY](SECURITY.md).

## Which local-llm.net project should I use?

| If you want to... | Use |
|---|---|
| Run local models today: a production server and in-process bindings, backed by llama.cpp | [mullama](https://github.com/local-llm-net/mullama) |
| Run many model architectures in pure Rust | [unillm](https://github.com/local-llm-net/unillm) |
| Understand GPU serving, with every inference step an inspectable micro-op | [rullur](https://github.com/local-llm-net/rullur) |
| Measure honestly: evaluation methodology and AOT-compiled deployment bundles | [smid](https://github.com/local-llm-net/smid) |
| Run GGUF models from .NET | [llmdot](https://github.com/local-llm-net/llmdot) |
| Run models on-device in a Flutter / mobile app | [llamafu](https://github.com/local-llm-net/llamafu) |
| Use a desktop app to chat with local models and your documents | [clowd](https://github.com/local-llm-net/clowd) |
| Explore an experiment: LLM inference in a bare-metal unikernel | [cllm](https://github.com/local-llm-net/cllm) |
| Learn how LLMs work by building one | [zigllm](https://github.com/local-llm-net/zigllm) |

---

## Part of the local-llm.net stack

**[local-llm.net](https://www.local-llm.net)** builds open-source LLM inference for every language and every device — *LLM inference, everywhere.* This project is one of nine:

| Project | Language | What it does |
|---|---|---|
| [mullama](https://github.com/local-llm-net/mullama) | Python · Node · Go · PHP · Rust · C | Local LLM runtime & server, drop-in Ollama alternative |
| [unillm](https://github.com/local-llm-net/unillm) | Rust | Modular pure-Rust inference runtime, 47 architectures implemented (LLaMA validated with real weights) |
| [llamafu](https://github.com/local-llm-net/llamafu) | Dart / Flutter | On-device inference for mobile apps |
| [llmdot](https://github.com/local-llm-net/llmdot) | C# / .NET | Local GGUF inference for the .NET ecosystem |
| [cllm](https://github.com/local-llm-net/cllm) | C | Bare-metal unikernel — boots and serves HTTP; linking inference in is in progress |
| [zigllm](https://github.com/local-llm-net/zigllm) | Zig | Learn LLMs by building one, from tensors to text |
| [clowd](https://github.com/local-llm-net/clowd) | Rust / Tauri | CPU-first desktop AI assistant with document RAG and MCP tools |
| [rullur](https://github.com/local-llm-net/rullur) | Rust | Transparent inference engine, every step an inspectable micro-op |
| smid **(this project)** | Rust | Compile a known LLM deployment into an immutable .smid bundle |

[www.local-llm.net](https://www.local-llm.net) · docs.local-llm.net (coming soon) · [github.com/local-llm-net](https://github.com/local-llm-net)
