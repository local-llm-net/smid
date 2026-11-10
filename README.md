# Smid

**Research libraries** for ahead-of-time, exact-quality LLM deployment
compilation — plus an optional paid lab harness under `ops/`.

Smid is not a commercial inference product. The strongest retained same-host
result for Qwen2.5-7B / NVIDIA L4 / `throughput-batch-8` is **≈0.356×** pinned
tuned vLLM. That falsifies the old product gate; it does not delete the useful
opinions or code.

> **Code is cheap. Opinions are not.**  
> Start with [docs/ECOSYSTEM.md](docs/ECOSYSTEM.md) and [docs/GOALS.md](docs/GOALS.md).

## Libraries vs lab

| Path | What it is |
|---|---|
| **`crates/`** (default members) | Ecosystem libraries: IR, ingest, selection, CUDA codegen, runtime, eval, bench |
| **`ops/`** (opt-in packages) | Lab harness: `smid-lab`, storage, orchestrate, Vast, campaigns, xtask |

```bash
# Research libraries (default)
cargo check
cargo test

# Optional lab harness
cargo check -p smid-lab
cargo run -p smid-lab -- --help
```

## Opinions (short)

1. Exact tokens by default; approx needs a budget.
2. Specialize offline for one known model + GPU + workload.
3. Ship content-addressed, fail-closed `.smid` artifacts.
4. Attribute end-to-end time before writing kernels.
5. Publish negative results.

## Layout

- `crates/` — reusable research libraries (root workspace)
- `docs/` — goals, ecosystem utility, evaluation, ADRs
- `ops/` — paid reproduction harness (separate workspace)
- `progress/` — pointer to Git-archived run journals

## License

Apache-2.0. See [LICENSE](LICENSE), [CONTRIBUTING](CONTRIBUTING.md),
[SECURITY](SECURITY.md).
