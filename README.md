# Smid

**Experimental research testbed** for ahead-of-time compilation of a stable LLM
deployment into an immutable `.smid` bundle.

Smid is not a commercial inference product. It exists to state, measure, and
falsify hypotheses about dedicated-deployment specialization under an
**exact-quality** contract.

> Best retained result on the original Qwen2.5-7B / NVIDIA L4 /
> `throughput-batch-8` protocol: **≈0.356×** pinned tuned vLLM.
> Smid makes no “faster than vLLM” claim.

Start with the research goals: **[docs/GOALS.md](docs/GOALS.md)**.

## Research questions (summary)

1. Can offline specialization beat a strong general runtime on one fixed model +
   GPU + workload, without changing tokens?
2. Can deployment decisions be packaged as content-addressed, auditable
   artifacts?
3. Can optimization be forced to follow time attribution instead of kernel
   folklore?

The commercial reading of the 1.7× L4 gate is retired. The measurement protocol
remains so the negative result stays reproducible. See
[STATUS](docs/STATUS.md) and the
[commercial relevance survey](docs/research/commercial-relevance-survey.md).

## Quick start

Rust is pinned in `rust-toolchain.toml`. CUDA is optional locally and required
for GPU execution.

```bash
cargo xtask doctor
cargo xtask dev check
cargo xtask dev test --package smid-runtime
```

Optional remote reproduction uses an explicit env file:

```bash
cp .env.example .env.local
cargo xtask doctor --env-file .env.local --online
cargo xtask launch                         # dry-run only
```

Paid provider work requires `--confirm-spend`
([GPU operations](docs/development/GPU-OPERATIONS.md)).

## Layout

| Path | Role |
|---|---|
| `crates/` | Compiler, runtime, eval, orchestration |
| `campaigns/` | Small set of research reproduction plans |
| `docs/GOALS.md` | Why this tree exists |
| `docs/` | Architecture, evaluation, ADRs, research notes |
| `xtask/` | Local/remote workflows |
| `progress/` | Pointer to Git-archived evidence |

## License

Apache License 2.0. See [LICENSE](LICENSE), [CONTRIBUTING](CONTRIBUTING.md), and
[SECURITY](SECURITY.md).
