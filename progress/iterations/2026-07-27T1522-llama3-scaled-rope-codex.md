# llama3-scaled-rope
kind: iteration   agent: codex   ts: 2026-07-27T15:22:32Z
git_sha: 40930d4
files: [crates/smid-ir/src/ops.rs, crates/smid-ir/src/archive.rs, crates/smid-ingest/src/ir_builder.rs, crates/smid-runtime/src/engine.rs, crates/smid-codegen-cuda/src/kernels.rs, crates/smid-codegen-cpu/src/kernels.rs]

## Change

Add a schema-v9 Llama 3.1/3.3 RoPE scaling contract. Ingestion lowers the
checkpoint's factor, original context, and low/high wavelength thresholds into
one exact inverse-frequency divisor per rotary pair. The Rust runtime and
emitted CUDA/AMX/AVX-512/SVE2 kernels consume that shared table.

## Verify

- The lowering matches the official three-region formula: high-frequency
  passthrough, low-frequency scaling, and smooth interpolation in between.
- A canonical Llama 3.1 config produces both endpoint factors and a
  medium-frequency factor; a compact reference fixture pins exact divisors.
- Runtime numeric checks prove that each split-half rotary pair receives its
  own divisor.
- Schema-v9 archive round-trip preserves the Llama3 factor table.
- Generated CPU/CUDA regressions prove the static factor table is used without
  LongRoPE's dynamic schedule or attention scaling.
- Partial and interleaved rotary layouts fail closed.
- Full workspace tests passed with one existing diagnostic component test
  ignored.
- Workspace clippy with `-D warnings`, rustfmt check, and `git diff --check`
  passed.
- This host has no `nvcc` or NVIDIA device, so strict CUDA validation remains
  pending.

## Next

Build and upload the schema-v9 release, pin L1 to its immutable artifact, and
perform read-only storage/Vast preflight. Do not provision paid compute without
fresh explicit approval.
