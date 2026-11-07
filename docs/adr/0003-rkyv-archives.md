# ADR 0003 — rkyv archives with explicit schemas

- Status: accepted

## Decision

Smid-produced IR, analysis, and deployment artifacts use validated rkyv
archives behind a magic header and explicit schema version. Readers validate
before exposing archived data and fail closed on unsupported versions.

## Consequences

Loading can be mmap-oriented and avoids reparsing large structures. Schema
changes require compatibility fixtures or an intentional rebuild/migration.
Archive bytes participate in content identity.
