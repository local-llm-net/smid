# ADR 0018 — Research testbed restructure

- Status: accepted
- Date: 2026-11-10

## Decision

Restructure the working tree around Smid as a **research testbed**:

- `docs/GOALS.md` is the primary statement of purpose.
- `docs/STATUS.md` holds retained evidence; product roadmap docs are gone.
- `campaigns/` keeps only reproduction plans needed for layers, the paired L4
  protocol, attribution, and smoke.
- Detailed `progress/runs` and `progress/iterations` leave the working tree;
  Git history remains the archive (ADR 0016).

## Rationale

After retiring the commercial thesis (ADR 0017), the repo still carried product
roadmap language and a large journal of optimization hunts. That obscured the
scientific use case: a narrow, measurable compiler/runtime experiment bed.

## Consequences

Links must point at GOALS/STATUS. New campaigns require a research question.
Do not recreate a second archive directory for deleted progress files.
