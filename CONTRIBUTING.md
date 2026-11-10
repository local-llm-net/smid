# Contributing

Smid is a research testbed. Read [docs/GOALS.md](docs/GOALS.md) first.

Useful contributions improve measurement honesty, shrink surface area, clarify
boundaries, or make a reusable compiler/bundle piece easier to extract.
Marketing claims and unmeasured “speedups” are out of scope.

Before changing code:

1. Read [GOALS](docs/GOALS.md), [STATUS](docs/STATUS.md), [ARCHITECTURE](docs/ARCHITECTURE.md), and any relevant ADR.
2. State the expected correctness or measurement effect. For performance work,
   include wall-time share and an optimistic bound ([OPTIMIZATION](docs/OPTIMIZATION.md)).
3. Prefer extending an existing typed surface over adding parallel scripts or docs.

```bash
cargo xtask doctor
cargo xtask dev check
cargo xtask dev test --package <affected-package>
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

GPU claims follow [EVALUATION](docs/EVALUATION.md). Optional paid work follows
[GPU-OPERATIONS](docs/development/GPU-OPERATIONS.md) and requires
`--confirm-spend`.
