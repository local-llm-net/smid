# Contributing

Smid is an experimental open-source research prototype. Contributions should
improve correctness, measurement honesty, documentation clarity, or reusable
compiler/bundle components. Do not add marketing claims or performance numbers
that lack retained paired evidence.

Before changing code:

1. Read [NOW](docs/NOW.md), [ARCHITECTURE](docs/ARCHITECTURE.md), and the
   relevant ADR.
2. State the expected correctness or measurement effect. For performance work,
   include the affected wall-time share and an optimistic bound.
3. Prefer extending an existing typed surface over adding a new provider script,
   env contract, or parallel document.

## Local checks

```bash
cargo xtask doctor
cargo xtask dev check
cargo xtask dev test --package <affected-package>
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

GPU claims follow [EVALUATION](docs/EVALUATION.md). Optional paid work follows
[GPU-OPERATIONS](docs/development/GPU-OPERATIONS.md) and always requires the
explicit spend flag. Append evidence under `progress/`; never rewrite a prior
run or iteration entry.

## Review bar

Public API, archive schema, exact/approximation semantics, provider mutation,
credential handling, cost ceilings, and benchmark protocol changes need
explicit review. New approximate algorithms require a declared quality budget.
