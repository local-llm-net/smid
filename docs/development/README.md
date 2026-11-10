# Development (research libraries)

The root workspace is library-only. `ops/` has its own Cargo workspace for the
optional lab harness.

## Local loop

```bash
cargo check
cargo test
cargo test -p smid-runtime
cargo test -p smid-eval
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

## Lab harness

```bash
cargo check -p smid-lab -p xtask
cargo run -p smid-lab -- --help
```

See [ops/README.md](../../ops/README.md) and `ops/GPU-OPERATIONS.md` for
credentials and spend controls.

## Cache policy

Prefer keeping build artifacts and HF inputs under `.cache/smid/` when using
the lab xtask. Do not check large binaries or `.smid` files into git.
