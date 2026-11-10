# Smid agent briefing

Read `README.md`, `docs/ECOSYSTEM.md`, and `docs/GOALS.md` before acting.

## Objective

Smid’s durable contribution is **opinionated research libraries**, not a
throughput product. Best retained L4/batch-8 result ≈0.356× vLLM. Never claim
Smid is faster than vLLM. Code is cheap; do not dilute the opinions.

## Workspaces

- **Root:** `smid-ir` … `smid-bench` / `smid-eval` — ecosystem surface
- **`ops/`:** `smid-lab`, storage, orchestrate, Vast — optional paid lab

```bash
cargo check
cargo test
cargo check -p smid-lab
```

## Invariants

- exact by default; no silent lowering;
- content-addressed `.smid` bundles;
- paired evidence for performance claims;
- keep provider/spend automation inside `ops/`;
- Git history archives deleted docs and journals.
