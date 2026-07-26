# device-argmax-boundary
kind: iteration   agent: codex   ts: 2026-07-26T23:28:00Z
git_sha: 884a6d7
files: [crates/smid-codegen-cuda/src/kernels.rs, crates/smid-runtime/src/engine.rs, crates/smid-component-tests/src/l1.rs, crates/smid-component-tests/src/l2.rs, crates/smid-cli/src/main.rs, campaigns/l1-real.yaml]

## Change

Replace the unused serial Reduce::Argmax CUDA body with a deterministic
256-thread row reduction, register and dispatch it for device-resident logits,
and copy back only one f32 token index per selected row. Preserve batched
decode's one-result-per-request behavior and prefill's final-row-only behavior.
Add exact 1x257 and 4x257 L1 reference cases under `kernel:reduce`.

Also make paid L1 strict mode require device activations, a live CUDA device,
and compiled kernels for every non-bf16 case. The generated onstart script now
enables device activations for both L1 and L2.

## Why

Greedy decode previously synchronized and copied the entire vocabulary tensor
to the CPU for every token, then scanned it serially. Qwen2.5-7B has 151,936
logits, about 607 KB per request per decode step, even though the caller needs
four bytes. The old emitted Reduce kernel was serial, used an incompatible
u32 output ABI, and was never dispatched.

## Verify

- `cargo test --workspace --no-fail-fast --quiet` — 470 passed, 1 ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Local `component-tests kernels --only-tag kernel:reduce` selected the
  single-row and four-row cases and passed both.
- Codegen regression checks parallel scanning, stable lowest-index ties, and
  the runtime's f32 output ABI.
- Pure runtime policy covers single decode, batched decode, final-row prefill,
  zero rows, and non-divisible logits.
- CUDA execution remains pending a fresh paid-run approval.

## Next

Publish a clean release artifact containing both the attention cache-growth
and device-argmax changes, then read-only preflight a two-tag L1 run. Follow
with a narrow CUDA run only after fresh operator approval.
