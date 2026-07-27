# transient-device-output-pool
kind: iteration   agent: codex   ts: 2026-07-27T13:16:27Z
git_sha: 5daebbc
files: [crates/smid-runtime/src/engine.rs, crates/smid-runtime/src/server.rs, campaigns/l1-real.yaml, campaigns/l3-serve.yaml, campaigns/l4-bench-diag.yaml, campaigns/l4-bench.yaml, campaigns/l4-smoke-batch8.yaml, campaigns/l4-smoke-smollm2.yaml]

## Change

Add a bounded exact-size reuse cache for transient CUDA output slices. Modern
devices already let cudarc use stream-ordered `cuMemAllocAsync`, but every
projection still paid a host/API allocation and free call. After graph
liveness reaches zero, the engine now recycles a device activation only when
`Arc::try_unwrap` proves no alias remains. A later output with the identical
element count can rent that slice without another driver allocation.

Keep the cache bounded at 256 MiB by default and at eight buffers per logical
shape. `SMID_DEVICE_OUTPUT_POOL_BYTES=0` disables retention. Rejected slices
are dropped outside the cache mutex, and host-return paths, argmax, batched
decode attention, ragged-prefill attention, fused kernels, and ordinary
device ops all follow the same allocation/recycling policy.

Expose cache limit, retained bytes, driver allocations, and reuse hits in
`/health.device_output_pool`. Pin the 256 MiB bound explicitly in all six CUDA
campaigns so performance runs have reproducible memory policy and the setting
participates in campaign identity.

## Verify

- Exact-size pool regressions reject shape mismatches, enforce total-byte and
  per-shape ceilings, preserve accounting across reuse, and prove the zero-byte
  disable mode.
- Graph-liveness regression now verifies that fan-out releases return no
  activation before the final consumer and return the exact dead set afterward.
- CPU-engine telemetry starts with zero cached bytes, allocations, and reuses.
- All six CUDA campaign YAMLs parse in offline dry-run mode.
- Full workspace tests passed, including all 94 runtime tests and the
  pre-existing single ignored component test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.
- CUDA kernel source was unchanged; the previously compiled exact sm80/sm90
  source remains the active codegen baseline.
- No paid instance was provisioned.

## Next

Build, upload, and pin the refreshed release, repeat the 13-case local slice,
and run read-only L1 preflight. With fresh explicit approval, require non-zero
`device_output_pool.reuses` and compare allocation counts after warm-up on a
real multi-token decode before treating the cache as a measured speedup.
