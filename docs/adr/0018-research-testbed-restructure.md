# ADR 0018 — Research testbed restructure

- Status: accepted
- Date: 2026-11-10

## Decision

Restructure the working tree around Smid as a **research testbed**, later
framed as opinionated libraries (see ecosystem docs):

- `docs/GOALS.md` is the primary statement of purpose.
- `docs/STATUS.md` holds retained evidence; product roadmap docs are gone.
- `docs/ECOSYSTEM.md` states reusable opinions and crate boundaries.
- Reproduction plans live under `ops/campaigns/` (L0–L4, attribution, smoke).
- Detailed `progress/runs` and `progress/iterations` leave the working tree;
  Git history remains the archive (ADR 0016).

## Rationale

After retiring the commercial thesis (ADR 0017), the repo still carried product
roadmap language and a large journal of optimization hunts. That obscured the
scientific use case: a narrow, measurable compiler/runtime experiment bed and
a library surface others can reuse.

## Consequences

Links must point at ECOSYSTEM/GOALS/STATUS. New campaigns require a research
question and live under `ops/`. Do not recreate a second archive directory for
deleted progress files.
