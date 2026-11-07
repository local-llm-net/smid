# ADR 0002 — Rust for the maintained stack

- Status: accepted

## Decision

Compiler stages, runtime, storage, orchestration, provider clients, CLI, and
operator tasks are Rust workspace crates. Small Python helpers may generate or
compare fixtures but do not own production workflows.

## Consequences

Contracts and errors are shared across local and remote paths. `cargo xtask` is
the entry point. A new shell script must be a thin wrapper, not an alternate
implementation or dependency installer.
