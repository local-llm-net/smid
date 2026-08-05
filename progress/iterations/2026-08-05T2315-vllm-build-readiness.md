# vllm-build-readiness
kind: iteration   agent: root   ts: 2026-08-05T23:15:00Z
files: [crates/smid-bench/src/runner.rs, crates/smid-cli/src/main.rs]

## Change

Completed the Smid half of the acceptance path, then repaired two baseline
readiness defects exposed by current vLLM 0.25.1:

- install `python3-dev` in the bounded worker prelude because Triton compiles a
  CUDA helper extension containing `#include <Python.h>` during first startup;
- inspect process-baseline liveness on every health poll and fail immediately
  when the child exits, rather than burning the remainder of a 600-second cold
  load window against an empty port.

The liveness path preserves the real-benchmark integrity contract: it returns
a hard error and never emits synthetic rows.

## Evidence

- Run `63d181cb-073f-4297-8cff-6c6dac1514a6` reached CUDA-ready Qwen2.5-7B in
  382 seconds on L4, retained 2,181,322,752 host-weight bytes under the
  2.25-GB ceiling, completed two warmups, passed the bounded quality floor at
  MMLU 100.00, and measured Smid at 15.90 tok/s.
- Smid was killed and reaped before vLLM, proving same-host GPU isolation.
- vLLM loaded the model and reached TorchInductor, then failed at
  `cuda_utils.c:7:10: fatal error: Python.h: No such file or directory`.
- The failed run retained both engine logs, wrote no synthetic benchmark JSON,
  and tore down at $0.1451.
- A process-crash regression test proves the health path reports exit status
  within 0.5 seconds; the generated L4 script test requires the full
  venv/pip/Python-header package set.

## Next

Publish the repaired worker and rerun the same single L4 cell. The next run
should finally yield paired structured Smid/vLLM rows; use the measured ratio
to prioritize a larger, evidence-driven performance batch.
