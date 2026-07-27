# scheduler-admission-bench
kind: iteration   agent: codex   ts: 2026-07-27T12:37:53Z
git_sha: a9b3c5d
files: [crates/smid-bench/Cargo.toml, crates/smid-bench/benches/scheduler_admission.rs]

## Change

Add a Criterion target for scheduler admission policy. The first workload
constructs the full mixed-prompt path through eight cache-fit bypasses and the
starvation boundary. The second prepares a saturated 256-request queue outside
the timed region, then measures 64 atomic overload decisions.

Both benchmarks assert their semantic outcome on every sample so a faster but
incorrect policy cannot silently produce a favorable timing.

## Verify

On the local release benchmark profile with 20 samples, a one-second warm-up,
and a two-second measurement window:

- `scheduler/cache_fit_bypass_to_fairness_limit` measured
  3.1998-3.2459 microseconds with a 3.2206-microsecond point estimate.
- `scheduler/reject_64_from_saturated_256_request_queue` measured
  25.788-26.771 microseconds with a 26.237-microsecond point estimate.
- The latter is about 410 nanoseconds per rejected request, including request
  construction and drop, while the pre-filled queue setup is excluded.
- Full workspace tests passed, including all 89 runtime tests and the
  pre-existing single ignored component test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.

## Next

Retain these workloads as scheduler policy regression baselines. Add
machine-readable Criterion threshold checks only after collecting repeated
results on the pinned campaign host class; local wall-clock values should not
be promoted to cross-machine release gates.
