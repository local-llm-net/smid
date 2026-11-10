# Contributing

Read [docs/ECOSYSTEM.md](docs/ECOSYSTEM.md) and [docs/GOALS.md](docs/GOALS.md)
first. Prefer changes that sharpen an opinion or a library boundary over new
product surface.

## Root workspace (default)

```bash
cargo check
cargo test
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

## Ops packages (optional)

```bash
cargo check -p smid-lab -p smid-storage -p smid-orchestrate -p vastai-client -p xtask
cargo test -p smid-storage -p smid-orchestrate
```

Paid provider work requires `--confirm-spend` and follows
`ops/GPU-OPERATIONS.md`.

## Review bar

Archive schema, exact/approx semantics, and evaluation protocol changes need
explicit review. New approximate algorithms require a declared quality budget.
Do not move lab/provider code back into the root workspace without an ADR.
