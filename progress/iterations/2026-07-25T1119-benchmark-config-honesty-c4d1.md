# benchmark-config-honesty
kind: iteration   agent: codex   ts: 2026-07-25T11:19:15Z
git_sha: 8b56036
files: [crates/smid-cli/src/main.rs:2814, crates/smid-bench/src/harness.rs:251, campaigns/l4-bench-diag.yaml:1]

## Change

Made benchmark baseline, workload, and GPU target selection strict: empty,
duplicate, or unknown values now fail before opening an artifact or spawning a
server. Added exact A100 40/80 GB and diagnostic CUDA-spot reproducibility
protocols so reports preserve the requested hardware label instead of
misreporting every non-H200 run as H100.

Changed the benchmark model-name probe from `std::fs::read` to
`SmidBinaryArchive::open`, keeping multi-GB `.smid` weights mmap-backed rather
than temporarily loading the entire artifact into RAM. Updated the A100 L4
campaign notes and made its per-invocation operator gate explicit.

## Why

A campaign typo previously fell back silently to vLLM or `chat-mixed`, which
could spend an L4 run on a different experiment. The A100 diagnostic also used
`ReproProtocol::h100`, violating the report's hardware-citation contract, and
the metadata probe contradicted its own zero-copy comment by reading the full
model into memory.

## Verify

- `cargo test -p smid-bench` — 20 passed.
- `cargo test -p smid-cli bench_config_tests` — 3 passed.
- `cargo test --workspace --no-fail-fast` — 371 passed, 1 diagnostic ignored.
- Strict CLI smoke: unknown baseline, workload, and target each fail before a
  nonexistent binary is opened.
- `smid orchestrate --campaign campaigns/l4-bench-diag.yaml --dry-run` —
  one A100-80GB Qwen2.5-7B `chat-mixed` L4 job; no provisioning.

## Next

After credentials are supplied securely, validate object-store access and
build/publish a binary from the current commit. Present the exact A100 L4
campaign and spend ceiling for fresh operator approval before any live run.
