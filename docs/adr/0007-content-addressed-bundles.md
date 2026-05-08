# ADR 0007 — Content-addressed analysis bundles & binaries

- Status: Accepted
- Date: planning phase

## Context

Compilation is multi-stage and slow. Re-compilation with the same inputs should be a cache hit, not a redo. We need a stable, reproducible content-addressing scheme so the cache works.

## Decision

**Every cacheable artifact is keyed by `BLAKE3(canonical bytes)`.** The mapping from inputs to outputs is deterministic; same inputs → same output bytes → same hash → cache hit.

Specifically:

- IR artifact: hash of the rkyv-archived `IrModule` bytes.
- Analysis bundle: keyed by `BLAKE3(checkpoint_hash || target_id || calibration_id)` where each input is itself a stable hash.
- Selection annotation: keyed by `BLAKE3(analysis_bundle_hash || algorithm_library_version || target_id || solver_settings)`.
- Compiled `.smid` binary: keyed by `BLAKE3(selection_hash || compiler_version || target_id || compile_settings)`.

## Consequences

### Positive

- **Aggressive caching.** A Smid binary recompile that touches only the calibration set re-uses the IR + weight-structure-analysis cache; a recompile that touches only the algorithm library re-uses the IR + analysis. The slow stages don't redo on iteration.
- **Idempotence.** The same inputs *always* produce the same output. Tested in CI: ingest twice, compare bytes, fail on diff.
- **Concurrency without coordination.** Two compilers racing to compute the same artifact can deduplicate via sled CAS (`InFlight` → `Local`/`Remote`); see [adr/0004-sled-with-blobstore-trait.md](0004-sled-with-blobstore-trait.md).
- **Cross-machine cache sharing.** R2 is the cold tier; a teammate's compile result can be the basis of yours.
- **Auditable.** A `.smid` binary's hash chain says exactly what produced it.

### Negative

- **Determinism is a discipline, not a default.** Every stage must be deterministic. No timestamp baking, no PID embedding, no random initialisation without a seed. We test this in CI.
- **Hashing is not free.** BLAKE3 is fast but not free; we hash the order of GBs of weights at ingest time. Mitigation: `blake3` is multi-threaded; on a fast box it's bandwidth-limited, not CPU-limited.
- **Algorithm library version becomes part of the cache key.** Bumping the algorithm library version invalidates all selection caches that depend on it. This is correct behaviour but does mean a library bump ≈ "everyone recompiles." Mitigation: only bump for incompatible changes; semver discipline.

## The hash recipe (concrete)

```
checkpoint_hash    = BLAKE3(safetensors bytes)
target_id          = stable string identifier ("h100-sxm-80gb")
calibration_id     = BLAKE3(rkyv archive of CalibrationSet)
analysis_bundle_hash = BLAKE3(checkpoint_hash || target_id || calibration_id || analysis_method)
selection_hash     = BLAKE3(analysis_bundle_hash || algo_library_version || target_id || solver_settings)
binary_hash        = BLAKE3(selection_hash || compiler_version || target_id || compile_settings)
```

`||` is byte concatenation in fixed-length-prefixed form. We don't trust caller-supplied delimiters.

## What's in `analysis_method` / `solver_settings` / `compile_settings`?

These are small, content-hashed config blobs. They include:

- Sensitivity method (`gradient` / `hessian` / `empirical`) and parameters.
- Solver (`greedy-backtrack` / `ilp` / `learned`) and parameters.
- Compile-time flags (which algorithms to consider, which optimisations to enable, etc.).

Defaulting any of these means defaulting in the *binary representation*; we don't have a "if not specified, fall through to upstream default" hole.

## Garbage collection

The R2 layer is the source of truth for cold artifacts; the local sled cache is a hot tier. R2 lifecycle policies handle GC:

- PR-build artifacts: 14-day delete.
- Per-release artifacts: tagged retention (90 days unless tagged `release`).
- `release`-tagged: indefinite.

The local cache uses LRU eviction at the disk-pressure threshold.

## What is *not* content-addressed

- Calibration sets at construction time (they're hashed once they're built; the construction process is non-deterministic by design).
- Production telemetry / fingerprint validation results (they're snapshots in time, not artifacts).
- Per-customer LoRA-merged checkpoints (treated as a fresh checkpoint with a new hash).

## Alternatives considered

### Timestamp-based caching

Mtime / build-time stamps. Considered and rejected: not portable across machines, not stable across rebuilds.

### Source-location-based caching

Checkpoint path + commit SHA + flags. Brittle: a checkpoint copied to a new path looks different; a binary built on a different machine looks different.

### Caller-supplied cache keys

Easy to get wrong. We have one shot at this; we make it deterministic and computed from inputs.

## See also

- [adr/0003-rkyv-for-serialisation.md](0003-rkyv-for-serialisation.md).
- [adr/0004-sled-with-blobstore-trait.md](0004-sled-with-blobstore-trait.md).
- [../09-storage.md](../09-storage.md).
- [../04-analysis.md](../04-analysis.md).
