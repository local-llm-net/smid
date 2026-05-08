# ADR 0003 — rkyv for IR / bundle / binary serialisation

- Status: Accepted
- Date: planning phase

## Context

Smid produces three classes of large on-disk artifacts: IR (`module.smid-ir`), analysis bundles, and final `.smid` binaries. They are read repeatedly during compilation and runtime, must survive re-deployment cleanly, and must be content-addressable for caching to work.

We need a serialization format that is:

- Fast to load (mmap-friendly; no deserialize pass).
- Deterministic on output bytes (so hashes are stable).
- Versioned (we will evolve schemas).
- Validation-safe at trust boundaries (untrusted inputs).
- Not constrained to a single producer language.

## Decision

**[`rkyv`](https://rkyv.org/) 0.8.x.** All Smid-produced on-disk artifacts use rkyv archives with a `SMID\0` + version header.

## Consequences

### Positive

- **Zero-copy reads.** mmap the file; cast the byte range to `Archived<T>`; walk the structure. No allocation, no deserialize pass.
- **Deterministic output.** Same input data produces same byte output. We hash the canonical bytes for content addressing; this is what makes the cache work.
- **`bytecheck` validation.** At trust boundaries we run `rkyv::access::<ArchivedT, _>(&bytes)?` which structurally validates the archive before handing back the typed reference. For trusted internal cache hits we use `access_unchecked` for speed.
- **Schema versioning is in our hands.** We embed `SMID\0` + `u32` rkyv major + `u32` schema version + `u32` archive kind. A vN binary opening a vN−1 archive sees the version and either upgrades or refuses.
- **Used in production.** Bevy, c2pa, Embark Studios crates, Veloren. Mature enough.

### Negative

- **No trait objects.** rkyv requires concrete types. Our IR uses enum-dispatch instead. This is forced but also the right call (bounded op set; exhaustive match).
- **rkyv layout can shift across major versions.** We pin rkyv version in `Cargo.toml` and bake the rkyv major into our magic header; if we upgrade rkyv to a major that changes layouts, we increment our schema version and write a migration path.
- **Less mature than bincode / serde.** Smaller community; some ergonomic rough edges (e.g., the `derive(Archive)` macro produces auxiliary types that show up in error messages).

### Neutral

- **No JSON debugability.** Archives are binary, not human-readable. We provide `smid inspect` / `smid dump` CLIs that pretty-print archives back to debug forms.

## Alternatives considered

### bincode 2.x

Fast and stable, but allocates on read (no zero-copy). For our load patterns (large artifacts, many reads, mmap-friendly), this is the wrong choice. Acceptable for small on-the-wire frames.

### postcard

Compact and embedded-friendly. Same allocation issue as bincode for our use case. We do consider postcard for *small* over-the-wire messages (e.g., dispatcher → runner job specs).

### borsh

Deterministic, used in NEAR / Solana ecosystems. No validated reads; we'd have to layer that on top. Not zero-copy.

### Cap'n Proto / Flatbuffers / SBE

All zero-copy. We considered them but:

- Cap'n Proto Rust bindings are mature but verbose, and the schema-language step adds friction.
- Flatbuffers' Rust support is less polished.
- All require an external schema language (`.capnp`, `.fbs`); rkyv lets us derive from Rust types directly.

For a project that's Rust-end-to-end (per ADR 0002), rkyv is the better fit.

## Implementation notes

### Magic header convention

Every archive starts with:

```
+--------------------+ 0
| 'S' 'M' 'I' '\0'   |   magic
+--------------------+ 4
| u32 rkyv_major     |   so we know what reader to use
+--------------------+ 8
| u32 schema_ver     |   our own schema versioning
+--------------------+ 12
| u32 archive_kind   |   IR / bundle / binary / cache-entry
+--------------------+ 16
| u32 reserved (0)   |
+--------------------+ 20
| ... rkyv archive bytes (aligned to 16) ...
+--------------------+
```

Loading: read first 20 bytes, validate magic + version, then `rkyv::access` (or `access_unchecked` for trusted) on the remainder.

### Validation strategy

```rust
let archived = rkyv::access::<ArchivedGraph, rkyv::rancor::Error>(&bytes)?;
```

- `access` runs `bytecheck` validation. Use this at trust boundaries (loading user-uploaded calibration sets, model registry pulls).
- `access_unchecked` skips validation. Use this for trusted local cache hits.

### Content addressing

The hash is over the **canonical archived bytes** (the output of `to_bytes`), not the in-memory representation. rkyv's output is deterministic given the same input shape. We use `rkyv::util::AlignedVec` so the hashed bytes match exactly what gets written to disk.

We hash with **BLAKE3** (32-byte output, fast on CPU).

### Versioning

Pin rkyv minor in `Cargo.toml`. On rkyv major upgrade, increment our schema version, write a migration that reads the old schema and writes the new one (kept around for one schema version transition).

## See also

- [../09-storage.md](../09-storage.md).
- [../02-ir.md](../02-ir.md).
- [adr/0007-content-addressed-bundles.md](0007-content-addressed-bundles.md).
