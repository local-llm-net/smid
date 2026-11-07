# Contributing

Smid is focused on one launch gate: exact Qwen2.5-7B batch-8 throughput on L4.
Changes should either improve that outcome, make its evidence more trustworthy,
or strengthen the bundle boundary needed by the native and vLLM adapters.

Before changing code:

1. Read [NOW](docs/NOW.md), [ARCHITECTURE](docs/ARCHITECTURE.md), and the
   relevant ADR.
2. State the expected correctness or performance effect. For performance work,
   include the affected wall-time share and optimistic bound.
3. Avoid adding a provider script, alternate env contract, or documentation
   page when the existing typed surface can be extended.

Run the narrowest useful check during iteration and the workspace gate before
merging:

```bash
cargo xtask dev check
cargo xtask dev test --package <affected-package>
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

GPU claims follow [EVALUATION](docs/EVALUATION.md). Paid work follows
[GPU-OPERATIONS](docs/development/GPU-OPERATIONS.md) and always requires the
explicit spend flag. Append evidence under `progress/`; never rewrite a prior
run or iteration entry.

Public API, archive schema, exact/approximation semantics, provider mutation,
credential handling, cost ceilings, and benchmark protocol changes require
explicit review.
