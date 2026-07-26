# h100-result-hardening
kind: iteration   agent: codex   ts: 2026-07-26T19:42:22Z
git_sha: ccd0fdd
files: [campaigns/l4-bench.yaml,crates/smid-bench/src/report.rs,crates/smid-cli/src/main.rs,crates/smid-cli/src/orchestrate_smoke.rs,crates/smid-runtime/src/engine.rs]

## Campaign evidence

The one explicitly approved two-job H100 L4 invocation completed at total
spend `$2.5716`, below its hard `$20` session ceiling:

- `chat-mixed`, run `e5ee5ee0-5588-41c6-a0c0-8b18a8366835`, instance
  `45853803`: failed after 3600 seconds and `$2.2195`. No pre-apt `.STARTED`
  beacon, onstart log, capture, or marker was ever created. The rented
  container/onstart did not begin.
- `long-context-decode`, run `93c3b8b3-3903-488a-91ff-f263905eaf46`,
  instance `45858196`: infrastructure-success at `$0.3521`. The durable report
  measured smid at `11.08 tok/s`, `1397.40 ms` TTFT, and `0.00` MMLU versus
  vLLM at `117.43 tok/s`, `24.56 ms`, and `100.00` MMLU: `0.09x`, not an
  exit-bar result.

Post-run read-only preflight proved `0` active `smid-*` instances and `0`
account volumes. One unrelated account instance remained and was not touched.

## Root causes exposed

- The campaign runner returned hard-coded `1.0 tok/s` and `1.0x` whenever an
  `.OK` marker appeared, so stored telemetry contradicted the benchmark report.
- A host that never reached the first onstart instruction remained `running`
  and burned the full wall because only dead-host and final-marker checks
  existed.
- The paid trace showed activation-WMMA enabled on all 197 weighted
  projections and produced repetitive output with zero benchmark quality.
- Decode pads `m=1` to a 16-row WMMA tile. The runtime copied each padded
  projection GPU-to-host, truncated it, then copied it host-to-GPU: up to 394
  PCIe transfers per generated token.

## Change

- `smid bench --json-out PATH` writes the structured report rows.
- L4 uploads `benchmark.json` before `.OK`; failure to persist the measured
  result fails the job.
- The orchestrator requires and parses the measured smid row for real
  throughput, TTFT, MMLU, quality drop, and speedup telemetry.
- Live campaign runners require the pre-apt `.STARTED` beacon within 300
  seconds, cutting the observed blind-host failure from a one-hour burn to a
  five-minute bound.
- Padded WMMA output truncation now uses one contiguous device-to-device copy
  and never crosses PCIe while device activations are enabled.
- The consumed campaign is marked as requiring fresh approval. Its next-run
  draft removes unvalidated activation-WMMA and the inert f32-only fusion flag,
  retaining bf16 weights and device residency.

## Verify

- `cargo test -p smid-cli -p smid-bench -p smid-runtime` — 91 passed
- `cargo test --workspace --no-fail-fast` — 406 passed, 0 failed, 1 ignored
- `cargo check --workspace --all-targets`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- Structured-result regression uses the exact paid-run headline values and
  proves a missing measured smid row fails closed.
- Onstart regression proves JSON emission and required upload are present.
- `cargo fmt --all -- --check`
- `git diff --check`

No additional Vast instance was provisioned and no paid retry was attempted.

## Next

Run the full workspace gate, commit and push this checkpoint. Then validate the
weight-only Qwen path and the WMMA kernel against a real HF logits reference
before requesting a corrected paid campaign. Continue performance work on
decode launch count, bf16 fused epilogues, and truthful quality gates.
