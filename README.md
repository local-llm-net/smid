# Smid

**Website:** [smid.local-llm.net](https://smid.local-llm.net) ·
**GitHub:** [local-llm-net/smid](https://github.com/local-llm-net/smid)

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

## The local-llm.net stack

- [**mullama**](https://github.com/local-llm-net/mullama) — local LLM server + library, 6 native language bindings
- [**unillm**](https://github.com/local-llm-net/unillm) — modular Rust inference runtime, 47 architectures
- [**rullur**](https://github.com/local-llm-net/rullur) — transparent inference engine, inspectable micro-ops
- [**clowd**](https://github.com/local-llm-net/clowd) — CPU-first desktop AI assistant
- [**llmdot**](https://github.com/local-llm-net/llmdot) — local GGUF inference for .NET
- [**llamafu**](https://github.com/local-llm-net/llamafu) — on-device LLMs for Flutter
- [**cllm**](https://github.com/local-llm-net/cllm) — bare-metal C unikernel
- [**zigllm**](https://github.com/local-llm-net/zigllm) — learn LLMs by building one in Zig

Guides, tool directory and calculators: [local-llm.net](https://www.local-llm.net).
