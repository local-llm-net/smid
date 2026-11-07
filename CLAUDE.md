# Smid agent briefing

Read `README.md`, `docs/NOW.md`, and `docs/ARCHITECTURE.md` before acting.

## Objective

Prove or falsify >=1.7x exact throughput over pinned tuned vLLM for
Qwen2.5-7B `throughput-batch-8` on one L4, with matched quality and three
stable paired samples. The best retained Smid ratio is 0.356x. Do not describe
Smid as faster today.

## Current priority

Attribute >=90% of end-to-end Smid time, then implement only changes whose
optimistic bound materially closes the roughly 4.8x gap. Retain negative
results. The native runtime exists; the shared bundle capability manifest and
vLLM adapter are incomplete.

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
- use `apply_patch` for edits;
- progress runs/iterations are append-only; Git history archives deleted docs.

The maintained docs index is `docs/README.md`. Operational detail is in
`docs/development/GPU-OPERATIONS.md`. Historical narratives are not active
requirements.
