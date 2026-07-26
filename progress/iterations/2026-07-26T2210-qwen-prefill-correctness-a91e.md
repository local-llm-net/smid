# qwen-prefill-correctness
kind: iteration   agent: codex   ts: 2026-07-26T22:10:00Z
run_id: 93c3b8b3-3903-488a-91ff-f263905eaf46
files: [crates/smid-runtime/src/scheduler.rs, crates/smid-runtime/src/engine.rs, crates/smid-codegen-cuda/src/kernels.rs, crates/smid-cli/src/main.rs, crates/smid-ingest/src/checkpoint.rs]

## Change

Corrected two deterministic generation defects exposed by the first measured
Qwen2.5-7B H100 run. The scheduler now emits the first completion token
produced by prefill instead of immediately decoding it and silently dropping
it. CUDA RoPE now derives the prompt row from `row_size` and rotates each row
at `base_position + row`, matching the existing CPU prefill reference.

The compile path also now builds one canonical checkpoint-native weight plan,
records linear weights as `[out_features, in_features]`, and fails before
analysis/codegen if a tensor is missing, malformed, or cannot be converted to
bf16. Safetensors metadata and tensor reads use mmap rather than allocating
full multi-GB shard copies.

## Why

Run `93c3b8b3-3903-488a-91ff-f263905eaf46` reached a real H100 measurement
but produced repetitive low token IDs and MMLU 0. With device activations
enabled, every token in GPU prefill was rotated at position zero across all 28
Qwen layers. Separately, the prefill token was discarded at the scheduler
boundary, shifting every returned completion by one token. Both defects are
deterministic and directly affect exact-answer quality.

The local Qwen checkpoint passed the new required-name/shape/dtype preflight,
which rules out synthetic substitution as the cause of that run while making
future artifact corruption fail closed.

## Verify

- Real local Qwen2.5-7B compile preflight passed all packed tensors and emitted
  a complete 15 GB artifact; the temporary artifact was removed afterward.
- Focused scheduler regression proves the first emitted sequence is `[2, 0]`
  rather than the historically shifted `[0, ...]`.
- CUDA source regression proves RoPE uses `base_pos + row`.
- CPU sequence regression proves rows use consecutive absolute positions.
- Targeted crate tests and `cargo check --workspace` pass; full workspace
  validation follows before push.

## Next

Harden binary loading so truncated, missing, duplicate, or unsupported weight
entries fail closed at runtime, then validate the full workspace and push the
checkpoint. Continue offline Qwen attention/KV-cache parity work; do not launch
another paid L4 campaign without a new explicit approval.
