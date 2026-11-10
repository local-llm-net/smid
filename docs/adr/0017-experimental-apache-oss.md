# ADR 0017 — Experimental Apache-2.0 open-source launch

- Status: accepted
- Date: 2026-11-10
- Supersedes (commercial framing of): ADR 0013

## Decision

Publish Smid as an experimental open-source research prototype under the
Apache License, Version 2.0. Retire the commercial product thesis for the
Qwen2.5-7B / L4 / ≥1.7× vLLM niche. Keep retained negative evidence public.

## Rationale

Paired measurements never reached the commercial gate (best retained ≈0.356×).
A 2026 literature and market survey found that free runtimes and platform
compilers capture the specialization buyers would pay for, while a standalone
exact-quality 7B/L4 compiler has weak unit economics. Open-sourcing the
research tree preserves reusable ideas (bundles, exact paired eval,
attribution discipline) without competing as an inference product.

## Consequences

- `LICENSE` is Apache-2.0; crate metadata uses `license = "Apache-2.0"`.
- README, `docs/GOALS.md`, and `docs/STATUS.md` describe research status and
  forbid faster-than-vLLM claims; `docs/ECOSYSTEM.md` states reusable opinions.
- Default workspace members are libraries; `ops/` is the opt-in lab.
- `smid-dispatcher` is removed from the tree (history remains the archive).
- Commercial design-partner recruitment is not an active goal.
- Optional paid GPU reproduction remains ceiling-gated for research evidence.
