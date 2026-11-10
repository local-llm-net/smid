# Smid agent briefing

Read `README.md`, `docs/ECOSYSTEM.md`, and `docs/GOALS.md` before acting.

## Positioning

Smid is **opinionated research libraries** (Apache-2.0), not a commercial
inference product. Best retained L4 / batch-8 result ≈0.356× tuned vLLM.
Never claim Smid is faster than vLLM. Code is cheap; do not dilute the opinions.

## Workspaces / packages

- **Default members (`crates/`):** IR → ingest → analysis/selection → codegen →
  runtime → eval/bench — ecosystem surface
- **Opt-in (`ops/`):** `smid-lab`, storage, orchestrate, Vast, xtask, campaigns

```bash
cargo check
cargo test
cargo check -p smid-lab
```

## Invariants

- exact by default; no silent lowering;
- content-addressed `.smid` bundles;
- paired evidence for performance claims;
- keep provider / spend automation inside `ops/`;
- Git history archives deleted docs and journals.

Docs index: `docs/README.md`.
