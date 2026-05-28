# 09 — Storage

Smid has three on-disk artifact classes, all content-addressed:

1. **IR** — output of ingestion; describes the model.
2. **Analysis bundle** — output of analysis; describes weight structure + per-tile error budgets.
3. **`.smid` binary** — output of packaging; the deployable artifact (compiled code + packed weights + metadata + fingerprint).

Plus a fourth, mutable, **cache index** (sled) that maps content-hashes to local paths and remote (R2) URLs.

## Why rkyv

The artifacts are large (GB to tens-of-GB), read repeatedly during compile and at runtime, and have stable schemas across days/weeks of compiler iteration. [`rkyv`](https://rkyv.org/) gives us:

- **Zero-copy reads.** mmap the file, cast the byte range to `Archived<T>`, walk the structure. No deserialize pass, no allocation.
- **Deterministic layout.** The same input produces the same archive bytes. Critical for content-addressing.
- **`bytecheck` validation.** Untrusted archives can be structurally validated before access; trusted local cache hits skip validation.
- **Schema versioning.** We embed a magic + version header (see below).

We considered `bincode` (serializes well but allocates on read), `postcard` (compact but no zero-copy), `borsh` (deterministic but no validated reads). For our usage profile — large artifact, many reads, mmap-friendly — rkyv is right. See [adr/0003-rkyv-for-serialisation.md](adr/0003-rkyv-for-serialisation.md).

## Archive header convention

Every Smid-produced rkyv archive on disk starts with:

```
+-------------------+ 0
| 'S' 'M' 'I' '\0'  |   magic
+-------------------+ 4
| u32 rkyv major    |   so we know what reader to use
+-------------------+ 8
| u32 schema ver    |   our own schema versioning
+-------------------+ 12
| u32 archive kind  |   IR / bundle / binary / cache-entry
+-------------------+ 16
| u32 reserved (0)  |
+-------------------+ 20
| ... rkyv archive bytes ...                    aligned to 16
+-------------------+
```

Loading: read first 20 bytes, validate magic + version, then `rkyv::access` (or `access_unchecked` for trusted local cache hits) on the remainder. Refuse to load on any mismatch.

This is what makes forward-compat tractable: a v2 binary opening a v1 archive sees `schema_ver = 1` and either upgrades in-place or refuses with a clear error.

## Why sled

[`sled`](https://github.com/spacejam/sled) is the cache index. Workload:

- Keys are 32-byte BLAKE3 hashes.
- Values are tiny (path string, R2 URL, metadata).
- Big blobs (the actual archives) live on disk / R2; sled stores pointers, not bytes.
- Read-heavy: every compile lookups N cache keys before deciding what to recompute.
- Writes are sequential (cache promotion) and infrequent.

This is sled's *good* lane. Read-heavy, small values, hash keys, no transactional cross-key invariants. The known failure modes (RAM under heavy writes, GC amplification) don't bite us.

## The yellow flag

sled's last stable release is **0.34.7 from 2021**. A 1.0 has been "soon" for years; the repo sees infrequent commits. The user has explicitly mandated sled, so we honour it. We mitigate by keeping the cache abstraction thin:

```rust
// Illustrative — actual definition lands in Phase 0 Lane D's first PR.
pub trait BlobStore: Send + Sync {
    fn get(&self, hash: &[u8; 32]) -> Result<Option<BlobRef>>;
    fn put(&self, hash: &[u8; 32], blob: BlobRef) -> Result<()>;
    fn cas(&self, hash: &[u8; 32], expect: Option<BlobRef>, new: BlobRef) -> Result<bool>;
    fn iter(&self, prefix: &[u8]) -> impl Iterator<Item = (Vec<u8>, BlobRef)>;
}

pub enum BlobRef {
    Local { path: PathBuf, size: u64, mtime: SystemTime },
    Remote { url: String, size: u64 },
    InFlight { since: SystemTime },     // another process is computing this
}
```

`SledBlobStore: BlobStore` is the v1 implementation. Migrating to redb (which is actively maintained, has zero-copy reads, ACID transactions, and a stable on-disk format commitment) is a half-day if sled stagnates further. The escape hatch is in [adr/0004-sled-with-blobstore-trait.md](adr/0004-sled-with-blobstore-trait.md).

## Cache layout

sled has the concept of `Tree`s — separate keyspaces in one DB. We use one tree per cache class:

```text
.smid-cache/
├── db/                 # sled directory
│   ├── ir_cache        # tree: ir_hash -> BlobRef
│   ├── analysis_cache  # tree: bundle_hash -> BlobRef
│   ├── selection_cache # tree: selection_hash -> BlobRef
│   ├── codegen_cache   # tree: codegen_hash -> BlobRef
│   └── binary_cache    # tree: binary_hash -> BlobRef
└── blobs/              # actual archive files (or R2 mirrored locally)
    ├── ir/
    │   └── ab/cd/abcd...ef.smid-ir
    ├── analysis/
    │   └── ...
    └── ...
```

Concurrency: when two compilers race to compute the same artifact, sled's CAS lets the first writer win (`InFlight` → `Local`); the second compiler observes the in-flight entry and waits / pulls instead of redoing the work.

## R2 as cold tier

Cloudflare R2 is the source of truth for cold artifacts:

- Free egress means a CI box pulling a 70 GB analysis bundle isn't a cost event.
- S3-API-compatible, so `aws-sdk-rust` works against it with an endpoint override.
- 14-day lifecycle delete on transient artifacts (per-PR builds); permanent retention on tagged releases.
- Bucket layout: `s3://smid-artifacts/<class>/<ab>/<cdef...>.<ext>` mirroring the local CAS.

The cache index records both local path (hot tier) and R2 URL (cold tier). Misses on local trigger a pull from R2; misses on R2 trigger compute.

See [development/object-storage.md](development/object-storage.md) for the full bucket protocol and presigned URL flow.

## Sizes (rough, for planning)

| Artifact | Size for 8B | Size for 70B | Notes |
|---|---|---|---|
| IR (`module.smid-ir`) | ~3 MB | ~25 MB | Just shape + structure; no weights |
| CAS weights | ~16 GB | ~140 GB | safetensors-equivalent |
| Analysis bundle | ~500 MB | ~4 GB | Per-tile metadata + sensitivity scores |
| Selection annotation | ~5 MB | ~40 MB | Algorithm choices + fitted parameters |
| `.smid` binary | ~17 GB | ~150 GB | Code + weights + metadata + fingerprint |

Compile time, cold cache, single H100 box (rough): 8B in ~6 hours, 70B in ~48 hours.[^2] Re-compile after a calibration change with cached IR + cached weight-structure analysis: 8B in ~30 min, 70B in ~3 hours.

[^2]: 48 hours for 70B assumes greedy selection converges in ≤ 3 backtracks. If selection requires more iterations or an ILP solver is used, compile time expands proportionally.

## What this layer guarantees

- **Idempotence.** Same inputs → same outputs → same content hash. Tested in CI.
- **Cache safety.** The cache returns either a usable artifact or a clear miss. No partial / corrupted entries.
- **Forward-compat reads.** A vN binary can read all archives written by ≤ vN. Older archives upgrade or fail clearly.
- **No silent data loss.** Pre-promotion writes go to a temp file; rename is atomic; sled CAS handles concurrent writers.
