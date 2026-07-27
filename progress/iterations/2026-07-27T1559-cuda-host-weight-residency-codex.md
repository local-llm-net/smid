# cuda-host-weight-residency
kind: iteration   agent: codex   ts: 2026-07-27T15:59:45Z
git_sha: 3c68047
files: [crates/smid-ir/src/binary.rs, crates/smid-runtime/src/engine.rs, crates/smid-runtime/src/server.rs, docs/08-runtime.md]

## Change

Remove two redundant model-weight residency costs from CUDA startup. The binary
archive now exposes typed weight slices borrowed directly from its mmap instead
of cloning the entire raw section. After every weighted projection has a
device buffer, the engine releases its redundant host F32 copy while retaining
the embedding table, norm scales, biases, and any projection that actually
needs host fallback. `/health` reports retained host bytes and tensor count.

## Verify

- Zero-copy archive regression proves the returned tensor slice points into
  the binary raw-data mapping.
- CUDA-retention regression proves device-covered projections are released
  while implicit gather, norm, bias, and uncovered projection weights remain.
- CPU binary execution retains its full required weight and reports exact
  residency.
- Full workspace tests passed with one existing diagnostic component test
  ignored.
- Workspace clippy with `-D warnings`, rustfmt check, and `git diff --check`
  passed.
- The cached canonical Qwen2.5-7B checkpoint compiled end-to-end into a
  15,238,812,677-byte schema-v9 binary. A sandboxed serve probe completed model
  and engine initialization, then failed at the sandbox-forbidden TCP bind.
- Three ignored, reproducible schema-v3/v6/v7 Qwen build outputs were removed,
  reclaiming roughly 42 GiB. One current schema-v9 build remains for validation;
  available workspace storage is 155 GiB.
- CUDA-side steady-state savings require strict hardware observation; this
  host has no NVIDIA device.

## Next

Build and upload the optimized runtime release, pin L1 to its immutable
artifact, and perform read-only storage/Vast preflight. A future strict CUDA
run should assert reduced `host_weight_bytes` for a real model before the L4
benchmark.
