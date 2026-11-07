# ADR 0004 — Local cache index behind a storage trait

- Status: accepted

## Decision

The local content index uses sled behind Smid's storage abstraction. Large
blobs remain files or object-store objects; the index stores identities,
locations, and state rather than embedding model payloads.

## Consequences

Tests can use an in-memory implementation. Callers do not depend on sled APIs.
The repository-local cache is disposable except for explicitly retained HF
inputs and artifacts; remote immutable keys provide cross-machine identity.
