# l4-smid-quality-prefilter
kind: iteration   agent: codex   ts: 2026-07-26T20:55Z
git_sha: 8b0c364
files: [campaigns/l4-bench.yaml, crates/smid-cli/src/main.rs, crates/smid-cli/src/vastai_provider.rs]

## Change

Made the live Smid measurement mandatory for `smid bench`: server spawn,
health, and measurement failures now abort instead of continuing into an
expensive baseline-only comparison.

Added `--min-smid-mmlu` and threaded each workload's configured `min_mmlu`
through `JobContext` into the remote L4 command. The Qwen release campaign uses
a conservative absolute floor of 50 before baseline launch, while retaining
the stricter post-baseline MMLU-drop and speedup criteria. The prefilter also
rejects failed measurements, zero generated tokens, and non-finite or invalid
throughput/TTFT/MMLU values.

Corrected the subprocess safety-net test: Tokio `kill_on_drop` terminates the
child but cannot synchronously wait from `Drop`, so Linux may retain a zombie
entry until the parent exits. The test now accepts absent or zombie state as
terminated (and therefore CUDA-memory-releasing); all normal benchmark paths
continue to call explicit kill plus `wait().await`.

## Why

Paid H100 run `93c3b8b3-3903-488a-91ff-f263905eaf46` produced a repetitive
token cycle and 0 MMLU, yet the old flow still launched vLLM and completed the
whole comparison. Earlier error paths could likewise run baselines without any
measured Smid row. This gate turns gross model failure into an earlier,
diagnostic failure and avoids unnecessary baseline process/model-download
cost.

## Verify

- `cargo check --workspace --all-targets` — pass.
- `cargo test --workspace --no-fail-fast` — 415 passed, 0 failed, 1 ignored.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` —
  pass.
- `cargo fmt --all -- --check` — pass.
- `git diff --check` — pass.
- `cargo run -q -p smid-cli -- orchestrate --campaign campaigns/l4-bench.yaml
  --dry-run` — two jobs, no provisioning, absolute and relative gates printed.
- Unit fixture reproduces the paid result's 0 MMLU and proves it fails with
  `refusing to launch baselines`.
- No Vast instance was provisioned and no object-store data was mutated.

## Next

Trace the repeating Qwen token cycle to the first divergent operator. Build a
small, cheap GPU parity case for BF16 weight matmul plus Qwen attention biases
before re-enabling activation-WMMA or requesting another L4 release run.
