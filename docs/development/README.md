# Development

Default builds are **research libraries only**. Provider automation lives under
`ops/` as opt-in packages ([ECOSYSTEM](../ECOSYSTEM.md)).

## Library loop

```bash
cargo check
cargo test
cargo test -p smid-runtime
cargo test -p smid-eval
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
```

`cargo check` / `cargo test` without `-p` use `default-members` (libraries).
`cargo clippy --workspace` also covers `ops/` packages; use that when changing
lab code.

## Lab harness (optional)

```bash
cargo check -p smid-lab -p xtask
cargo run -p smid-lab -- --help
cargo run -p xtask -- doctor
```

Credentials and spend controls: [ops/README](../../ops/README.md) and
[ops/GPU-OPERATIONS.md](../../ops/GPU-OPERATIONS.md).

## OpenAI conformance tests

The official `openai` Python client against `smid-runtime` serving the tiny
synthetic Llama on CPU:

```bash
cargo build -p smid-lab
pip install -r tests/openai_conformance/requirements.txt
pytest tests/openai_conformance -v -rxX
```

What it checks and the known gaps: [OpenAI conformance](openai-conformance.md).

## Cache and artifacts

Prefer `.cache/smid/` for build outputs and HF inputs when using lab xtask.
Do not check large binaries or `.smid` files into git.

## Evidence

Tests prove contracts. Headline retained numbers live in
[STATUS](../STATUS.md). Older paid-run journals are in Git history
([progress/README](../../progress/README.md)).
