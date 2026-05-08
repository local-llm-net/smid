# ADR 0004 — sled (behind a `BlobStore` trait)

- Status: Accepted (with caveat)
- Date: planning phase

## Context

The cache index maps content-hashes (BLAKE3) to local paths and remote (R2) URLs. Workload:

- Keys: 32-byte BLAKE3 hashes.
- Values: tiny (path string, R2 URL, metadata).
- Big blobs (the actual archives) live elsewhere; the cache only stores pointers.
- Read-heavy: every compile lookups N cache keys before deciding what to recompute.
- Writes are sequential (cache promotion) and infrequent.

We need an embedded KV store, not a server. Two real options: [`sled`](https://github.com/spacejam/sled) and [`redb`](https://github.com/cberner/redb).

## Decision

**Use sled, behind a thin `BlobStore` trait abstraction.** Pin sled at 0.34.7 for stability. Wrap behind `trait BlobStore` so migration to redb is a half-day if sled stagnates further.

This is per-user direction at planning time. It would not be the natural recommendation otherwise.

## Consequences

### Positive

- **User mandate satisfied.** sled is what the project requirements call for.
- **Workload-fit is good.** Read-heavy, small values, hash keys, no cross-key transactions = sled's good lane. The known sled weak spots (RAM under heavy writes, GC amplification) don't bite this workload.
- **Mature for what it is.** Lots of production deployments since 2018-ish; the bugs that exist are mostly known and survivable.
- **Tree primitive.** sled has the concept of `Tree`s (separate keyspaces in one DB), which maps cleanly to our cache classes (`ir_cache`, `analysis_cache`, `codegen_cache`, `binary_cache`).
- **Atomic CAS.** `sled::Tree::compare_and_swap` is enough for cache promotion (`InFlight` → `Local` / `Remote`).

### Negative

- **sled is on maintenance status.** Last stable release is 0.34.7 from 2021. A 1.0 has been "soon" for years; preview crates exist (`sled-1.0.0-alpha.x`) but no stable 1.0 through 2025.
- **redb is the actively maintained, technically stronger alternative.** Zero-copy reads via mmap, ACID transactions, simpler code, format stability commitment, no allocation on read. Better choice on every measure *except* user mandate.
- **Memory-amplification under writes.** Not a current problem for our workload but a future-risk if write rate goes up.
- **Disk space amplification.** sled's GC sometimes spikes disk usage; not a problem at our cache size but a thing to watch.
- **API will eventually break on 1.0 migration** (if it ever ships). Our trait abstraction insulates us from that.

### Neutral

- **No multi-process access.** sled is single-process; we always have one dispatcher / compiler instance owning the cache directory. Multi-instance work proceeds via the R2 layer.

## The `BlobStore` trait

```rust
pub trait BlobStore: Send + Sync {
    fn get(&self, hash: &[u8; 32]) -> Result<Option<BlobRef>>;
    fn put(&self, hash: &[u8; 32], blob: BlobRef) -> Result<()>;
    fn cas(&self, hash: &[u8; 32], expect: Option<BlobRef>, new: BlobRef) -> Result<bool>;
    fn iter(&self, prefix: &[u8]) -> impl Iterator<Item = (Vec<u8>, BlobRef)>;
}

pub enum BlobRef {
    Local { path: PathBuf, size: u64, mtime: SystemTime },
    Remote { url: String, size: u64 },
    InFlight { since: SystemTime },     // another compiler is computing this
}
```

`SledBlobStore: BlobStore` is the v1 implementation. ~50 lines of wrapper. A second `RedbBlobStore: BlobStore` exists from day one as a feature-gated alternative for testing migration paths.

## Migration trigger

We move off sled to redb if any of:

- sled has not seen a stable release in 12+ months from now (roughly mid-2027), or
- We hit a sled bug in production that is on a stale issue tracker, or
- The `redb` migration path proves a half-day's work in practice (we test it).

The trait abstraction means migration is contained to one crate; everything else uses `BlobStore` and stays unchanged.

## Alternatives considered

### redb (preferred technically; user mandated sled)

Active maintenance, simpler code, stable on-disk format, ACID transactions, zero-copy reads via mmap. Would be the natural choice. Per user direction we picked sled; we keep redb on the bench.

### RocksDB

Battle-tested but C++; brings a build-dep we'd rather avoid in a Rust-everywhere stack (per ADR 0002).

### LMDB

Mature C library; same C-build-dep argument.

### Plain filesystem + flat files

For our workload it would actually work — keys become file paths, values become file contents. We considered it; rejected because we want atomic CAS for cache promotion (avoiding two compilers re-doing the same work), and rolling our own filesystem-CAS is more error-prone than using sled's.

## See also

- [../09-storage.md](../09-storage.md).
- [../development/object-storage.md](../development/object-storage.md).
- [adr/0007-content-addressed-bundles.md](0007-content-addressed-bundles.md).
