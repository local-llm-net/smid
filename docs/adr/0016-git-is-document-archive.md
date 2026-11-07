# ADR 0016 — Git history is the document archive

- Status: accepted
- Date: 2026-08-26

## Decision

The working tree contains only maintained documentation and immutable progress
evidence. Superseded roadmaps, target matrices, specifications, and duplicate
development guides are deleted. Git history is their archive.

## Consequences

No `archive/`, `old/`, or second roadmap tree is created. Links must point to
the maintained index. A deleted decision that becomes relevant is recovered
from Git, reconsidered, and written as a current ADR rather than copied back
unchanged.
