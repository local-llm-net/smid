# ADR 0006 — Target parameterization

- Status: accepted

## Decision

Hardware capabilities and legal lowerings are selected through explicit target
descriptors, not preprocessor forks or environment guesses. Bundle identity
records the target and relevant toolchain/runtime versions.

## Consequences

L4 is the only launch target and L40S is next, but extending targets remains a
bounded module. A target is not supported until its correctness and paired
benchmark protocols exist.
