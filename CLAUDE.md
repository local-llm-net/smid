# Smid agent briefing

Read `README.md`, `docs/GOALS.md`, and `docs/ARCHITECTURE.md` before acting.

## Objective

Smid is an **experimental research testbed** (Apache-2.0), not a commercial
inference product. The historical ≥1.7× exact Qwen2.5-7B/L4 vs tuned vLLM
target was **not met** (best retained ≈0.356×). Never claim Smid is faster
than vLLM.

Prefer honest measurement, smaller surface area, and reusable
compiler/bundle boundaries over new kernel bets or product framing.

## Current priority

Keep the tree buildable and goal-focused. Optional attribution work may still
precede any optimization hypothesis. Do not treat paid optimization campaigns
as an active product launch.

## Commands

```bash
cargo xtask doctor
cargo xtask dev check
cargo xtask launch
cargo xtask launch --env-file .env.local --preflight
```

Use `cargo xtask` for HF, Hetzner, Vast, launch, and cache operations. Env files
are explicit. Paid runs require `--confirm-spend`; destructive orphan cleanup
requires `--destroy --confirm-destroy`. Never create direct curl scripts for
provider APIs or put credentials in URLs.

## Invariants

- exact algorithms by default; no silent lowering fallback;
- content-addressed immutable bundles and pinned external revisions;
- same-host paired benchmarks with raw evidence;
- per-job and per-session spend ceilings;
- preserve unrelated user changes;
- Git history archives deleted docs and old progress journals.

Docs index: `docs/README.md`. Optional paid ops: `docs/development/GPU-OPERATIONS.md`.
