# Smid

**Experimental open-source research prototype.** Smid explores ahead-of-time
compilation of a stable LLM deployment into an immutable, content-addressed
`.smid` bundle for a known GPU target.

It is **not** a commercial inference product and makes **no performance claim**
against production runtimes. The strongest retained same-host measurement for
the original Qwen2.5-7B / NVIDIA L4 / `throughput-batch-8` protocol is about
**0.356×** pinned tuned vLLM at matched exact quality. That result falsifies
the original commercial throughput thesis for this niche.

## Why it still exists

General engines (vLLM, SGLang, TensorRT-LLM, and platform compilers) already
own serving. Smid is published as a research artifact for people who want to
inspect or extend:

- typed IR ingestion from Safetensors checkpoints
- exact-only algorithm selection with evidence-carrying archives
- CUDA codegen and a native OpenAI-compatible serve path
- cost-capped, same-host paired benchmark workflows
- a versioned capability manifest intended for dual adapters (native today;
  vLLM consumer still unfinished)

See the [commercial relevance survey](docs/research/commercial-relevance-survey.md)
for the literature and market reasoning behind the open-source pivot.

## Status

| Item | State |
|---|---|
| License | Apache-2.0 |
| Maturity | experimental / research |
| Exact L4 gate (≥1.7× vLLM) | **not met** (best retained ≈0.356×) |
| vLLM adapter | roadmap / incomplete |
| Multi-backend / non-CUDA | out of scope for this tree |
| Paid GPU campaigns | optional reproduction only |

Active work, if any, should prefer honest measurement (attribution) and
reusable compiler/bundle components over product claims.

## Quick start

Rust is pinned in `rust-toolchain.toml`. CUDA is optional for local checks and
required for real GPU execution.

```bash
cargo xtask doctor
cargo xtask dev check
cargo xtask dev test --package smid-runtime
```

Optional remote workflows need an explicit env file (never auto-sourced):

```bash
cp .env.example .env.local
cargo xtask doctor --env-file .env.local --online
cargo xtask launch                         # dry-run only
```

Paid provider runs require `--confirm-spend` and follow
[GPU operations](docs/development/GPU-OPERATIONS.md).

## Repository map

- `crates/` — compiler, runtime, storage, evaluation, orchestration
- `xtask/` — local and remote operator workflows
- `campaigns/` — immutable benchmark plans
- `docs/` — strategy, architecture, evaluation, research notes
- `progress/` — append-only run and iteration evidence (including negatives)

Maintained docs index: [docs/README.md](docs/README.md).

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). Performance claims require
[EVALUATION](docs/EVALUATION.md). Security reports: [SECURITY.md](SECURITY.md).

## License

Copyright Neul Labs contributors. Licensed under the
[Apache License, Version 2.0](LICENSE).
