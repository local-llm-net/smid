# Measured-window GPU saturation evidence

kind: iteration   agent: codex   ts: 2026-08-26T11:46:25Z
git_sha: working-tree
files: [crates/smid-bench/src/saturation.rs,crates/smid-bench/src/runner.rs,xtask/src/main.rs,campaigns/l4-splitk8-policy-qwen7b-l4.yaml]

## Change

Added fail-closed `nvidia-smi` sampling around only the measured benchmark
passes for both Smid and vLLM. Benchmark JSON now embeds a versioned saturation
summary with GPU identity, window, query integrity, GPU-busy percentiles,
memory-controller-active percentiles, memory use, and board power. The
north-star and four-regime screen require ten valid samples; the orchestrator
copies the Smid values into retained telemetry instead of zero placeholders.

Added `cargo xtask saturation validate` and a guarded `cargo xtask storage
fetch` path so a retained Hetzner object can be inspected locally without
ad-hoc S3 commands. Updated the maintained evaluation, optimization, current,
development, and GPU-operations documentation to distinguish this coarse
screen from achieved SM occupancy or true HBM bandwidth.

## Why

The retained 0.356x result did not say whether Smid was leaving the L4 idle,
keeping it busy with inefficient kernels, or driving memory traffic. That made
each new optimization hypothesis expensive and weakly ranked. The paired
saturation screen provides the first cheap discriminator and chooses the
workload for the more expensive Nsight attribution capture.

## Verify

- `cargo test -p smid-bench -p xtask` (33 tests passed)
- `cargo test -p smid-cli --bin smid` (84 tests passed)
- strict clippy for `smid-bench`, `xtask`, and `smid-cli` across all targets
- exact north-star and four-regime campaign dry-runs pass without provisioning
- formatting and `git diff --check` pass

## Next

Run the no-spend remote preflight, publish a source-matched binary, and retain
one paired batch-8 result with valid saturation for both engines. Use the
Smid/vLLM utilization difference to choose a single Nsight Systems/Compute
capture, then assign at least 90% of Smid time before selecting a kernel or
scheduler change. No paid run was made in this iteration.
