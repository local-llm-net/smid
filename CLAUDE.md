# Smid agent briefing

Read `README.md`, `docs/NOW.md`, and `docs/ARCHITECTURE.md` before acting.

## Objective

Smid is an **experimental Apache-2.0 research prototype**, not a commercial
inference product. The original ≥1.7× exact Qwen2.5-7B/L4 vs tuned vLLM gate
was **not met** (best retained ≈0.356×). Never claim Smid is faster than vLLM.

Prefer honest measurement, negative-result retention, and reusable
compiler/bundle components over new kernel bets or product framing.

## Current priority

Keep the tree buildable and honestly documented. Optional attribution work
(Wave D) may still precede any optimization hypothesis. Do not restart paid
optimization campaigns as if a commercial launch were in progress.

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
- progress runs/iterations are append-only; Git history archives deleted docs.

The maintained docs index is `docs/README.md`. Operational detail is in
`docs/development/GPU-OPERATIONS.md`. Historical commercial narratives are not
active requirements.
