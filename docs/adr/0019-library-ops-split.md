# ADR 0019 — Library workspace vs optional ops workspace

- Status: accepted
- Date: 2026-11-10

## Decision

Split the repository into:

1. **Default members** — research libraries (`smid-ir` … `smid-bench`) that
   express Smid’s reusable opinions.
2. **`ops/` packages** — optional lab harness (`smid-lab`, storage,
   orchestrate, Vast client, campaigns, xtask), still in the same Cargo
   workspace but excluded from `default-members`.

Exactness tags and mismatch evidence types live in `smid-eval` so library
consumers do not depend on object storage.

## Rationale

After retiring the commercial thesis, the paid orchestrator obscured what is
actually useful to the ecosystem. Code for providers is cheap to keep under
`ops/`; the scarce asset is a clear, opinionated library boundary. One Cargo
workspace preserves `workspace = true` deps; `default-members` enforces the
opinion in everyday builds.

## Consequences

- Plain `cargo check` / `cargo test` build libraries only.
- Docs lead with [ECOSYSTEM](../ECOSYSTEM.md), not campaign launch.
- Lab users opt in with `-p smid-lab` / `-p xtask`.
