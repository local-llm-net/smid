# benchmark-acceptance-dedup
kind: iteration   agent: codex   ts: 2026-07-26T20:24Z
git_sha: 96cf7e0
files: [campaigns/l4-bench.yaml, crates/smid-orchestrate/src/campaign.rs, crates/smid-orchestrate/src/orchestrator.rs, crates/smid-cli/src/main.rs, crates/smid-storage/src/dedup.rs]

## Change

Added typed, per-workload benchmark acceptance criteria for throughput, TTFT,
MMLU, MMLU drop, and baseline speedup. The L4 campaign now enforces the Phase-1
bars: chat speedup >= 1.7x, long-context decode speedup >= 2x, and MMLU drop
<= 0.1 percentage points for both. Dry-run output prints the active gates.

An infrastructure-complete `.OK` now becomes a failed job when measured
telemetry misses a gate. The real metrics and failure reason remain in
telemetry, and the run is excluded from the dedup-success index.

Replaced the live campaign's fresh-run-id dedup input with a stable v2
execution identity. It covers the immutable binary digest, model artifact,
model id, workload, layer, container image, runtime environment, GPU, and
pinned git SHA. Artifact preflight rejects keys that are not valid
content-addressed paths. Changing only acceptance policy checks cached
telemetry and refuses both false success and an automatic paid rerun.

## Why

Paid run `93c3b8b3-3903-488a-91ff-f263905eaf46` completed its harness but
measured 0 MMLU and 0.09x speedup. Before this change, completion alone could be
reported and deduplicated as Success. Separately, hashing a fresh run id made
every nominal dedup lookup miss, defeating the main compute-cost guardrail.

## Verify

- `cargo check --workspace --all-targets` — pass.
- `cargo test --workspace --no-fail-fast` — 413 passed, 0 failed, 1 ignored.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` —
  pass.
- `cargo fmt --all -- --check` — pass.
- `git diff --check` — pass.
- `cargo run -q -p smid-cli -- orchestrate --campaign campaigns/l4-bench.yaml
  --dry-run` — two jobs, no provisioning, both release gates printed.
- One pre-gate subprocess-reaping test attempt exceeded its existing 5-second
  timing bound; the isolated rerun and both subsequent package/full-workspace
  runs passed.
- No Vast instance was provisioned and no object-store data was mutated.

## Next

Use the preserved Qwen H100 logs and local artifact to build a cheap,
deterministic correctness gate before any newly approved L4 run. Prioritize the
first-token/logit divergence and keep the unsafe BF16-activation WMMA lane
disabled until a GPU parity layer proves it.
