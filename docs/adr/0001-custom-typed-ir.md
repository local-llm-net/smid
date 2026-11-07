# ADR 0001 — Custom typed graph IR

- Status: accepted

## Decision

Smid uses a small Rust-native typed SSA/dataflow IR rather than MLIR as its
canonical model representation. The IR models the transformer operations,
shapes, dtypes, storage identities, and fusion boundaries Smid actually needs.

## Consequences

The representation is easy to archive and inspect and does not add an LLVM/MLIR
toolchain to the operator path. Smid owns its validation and lowering work.
Target-specific concepts stay out of the portable graph until selection.
