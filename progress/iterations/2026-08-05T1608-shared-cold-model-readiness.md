# shared-cold-model-readiness
kind: iteration   agent: root   ts: 2026-08-05T16:08:00Z
files: [crates/smid-cli/src/main.rs]

## Change

Removed the benchmark-only 180-second Smid readiness deadline and made the
600-second cold-model bound authoritative for both L3 serving probes and L4
acceptance benchmarks. This remains fail-closed and bounded, but permits the
already-observed 240-338 second Qwen2.5-7B model-specialized CUDA build on L4
to finish before measurement.

The L3 generated shell now derives its displayed limit, loop bound, and
failure text from the same Rust constant consumed by the benchmark harness,
preventing the two validation paths from drifting again.

## Evidence

- Run `08feca3a-72ce-4fe2-9458-6a5b2d2977c4` accepted the exact L4 protocol,
  mmap-loaded the 15,238,812,677-byte Qwen artifact, loaded the exact runtime
  policy, targeted `sm_89`, and began promoting all 197 weighted matmuls.
- The worker stopped at precisely the stale 180-second benchmark deadline;
  server stderr showed forward progress and no CUDA, memory, policy, or model
  error. Teardown completed at $0.0603 without starting vLLM or recording a
  misleading baseline-only result.
- Release-profile regression tests cover the bounded/process-aware L3 script,
  generated Bash syntax, and exact L4 benchmark protocol. Formatting and diff
  checks pass.

## Next

Publish and pin the shared-readiness executable, then rerun the single Qwen7B
L4 gate. Once structured rows exist, batch implementation work around the
largest measured latency/throughput component rather than changing kernels
without end-to-end evidence.
