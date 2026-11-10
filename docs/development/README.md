# Development

`cargo xtask` is the only maintained workflow entry point. The `scripts/dev`
and `scripts/ops` files are thin aliases for environments that prefer scripts.

## Local loop

```bash
cargo xtask doctor
cargo xtask dev check
cargo xtask dev test --package smid-runtime
cargo xtask dev build --optimized --package smid-cli
cargo xtask dev portable             # dist/smid for paid Ubuntu 22.04 runs
```

The default dev/test profiles use Rust incremental compilation and line-table
debug info. `--optimized` uses the incremental `release-dev` profile. Official
performance binaries use Cargo's non-incremental `release` profile.

## Cache policy

All managed local state lives under `.cache/smid/`:

- `cargo/target/` — Rust build outputs;
- `hf/` — Hugging Face cache;
- `scratch/` — disposable intermediates;
- `artifacts/` — local immutable outputs, when used.

```bash
cargo xtask cache status
cargo xtask cache gc             # prints the plan
cargo xtask cache gc --confirm   # removes only scratch + incremental state
```

GC never deletes Hugging Face inputs or artifacts. Do not use blanket recursive
cleanup commands against the repository.

## Hugging Face inputs

Use an immutable commit SHA or fixed tag. `main`, `master`, and `latest` are
rejected. The fetch writes a hash manifest into the local directory.

```bash
cargo xtask hf fetch \
  --repo Qwen/Qwen2.5-7B-Instruct \
  --revision <COMMIT_SHA> \
  --local-dir .cache/smid/artifacts/qwen2.5-7b \
  --include '*.json' --include '*.safetensors'

cargo xtask hf verify --local-dir .cache/smid/artifacts/qwen2.5-7b
```

The tool invokes an already-installed `hf` CLI and records its version; it does
not install or upgrade Python packages during a workflow. Hugging Face's
[download guide](https://huggingface.co/docs/huggingface_hub/en/guides/download)
documents revision and local/cache controls.

## Evidence

Tests prove contracts. Headline retained numbers live in
[STATUS](../STATUS.md). Older paid-run journals are in Git history
([progress/README](../../progress/README.md)). Keep source changes and
evidence separate so a failed experiment remains useful.

Remote workflows, credentials, and spend controls are in
[GPU-OPERATIONS](GPU-OPERATIONS.md).

Benchmark JSON embeds measured-window saturation for each engine. Validate a
local or fetched artifact with:

```bash
cargo xtask saturation validate --report <benchmark.json>
```

This is the cheap utilization screen before an Nsight attribution capture; it
does not substitute for kernel timing or achieved-occupancy evidence.
