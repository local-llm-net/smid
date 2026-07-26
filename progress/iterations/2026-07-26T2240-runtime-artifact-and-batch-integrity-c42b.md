# runtime-artifact-and-batch-integrity
kind: iteration   agent: codex   ts: 2026-07-26T22:40:00Z
files: [crates/smid-ir/src/binary.rs, crates/smid-runtime/src/engine.rs, crates/smid-codegen-cuda/src/kernels.rs]

## Change

Made `.smid` loading fail closed for overflowing/out-of-bounds and duplicate
weight entries, malformed byte lengths, unsupported runtime dtypes, missing
IR-required weights, and IR/weight element-count mismatches. Device attention
now validates Q/K/V shapes and KV-cache capacity before launching writes.

Made RoPE row positioning explicit as `base + row * stride`: prefill uses
stride 1, same-age decode batches use stride 0, and other arithmetic sequences
use their exact stride. Irregular request ages take a correctness-preserving
per-request fallback.

Corrected batched decode reduction to return one argmax token ID per request.
The previous path retained only the final batch row and then interpreted the
already-reduced IDs as logits, which could return token zero for every request.

## Why

Production serving must never turn an unreadable model into zero/synthetic
weights. Separately, continuous batching must preserve each request's RoPE
position and output row; approximate average positions and a collapsed reduce
break model quality even when every individual kernel is numerically correct.

## Verify

- Archive regressions reject out-of-bounds and duplicate entries.
- Runtime regressions reject missing, wrong-sized, and unsupported weights.
- RoPE tests cover stride 1 prefill, stride 0 same-age batches, and irregular
  position detection.
- A two-request decode regression returns distinct expected IDs `[2, 0]` on
  both the batched and irregular-position fallback paths.
- Runtime, IR, CUDA-codegen tests, workspace check, clippy `-D warnings`, fmt,
  and diff integrity pass; full workspace validation follows before push.

## Next

Validate and push this checkpoint. Continue offline parity work by replacing
silent CPU fallback in release-gated CUDA serving with explicit execution-path
telemetry/failure, then expand family fixtures and benchmark gates. No paid L4
run without a new explicit approval.
