# Runtime-policy fetch contract

## Live failure localization

- Run `e4ba32d5-574f-40a4-8985-92ebbcb02fb1` reached L4 instance `46788990` on Vast offer `36610194` and stopped at `$0.0297`.
- The model artifact downloaded at roughly 80 MiB/s, and the longer L3 readiness loop surfaced one-minute JIT progress instead of misclassifying the run at 120 seconds.
- The generated policy-fetch command contained a literal leading `+` before its S3 source. AWS rejected the destination as an unknown option, but the non-`set -e` onstart continued after the failed fetch and missing atomic rename.
- The CUDA engine completed 217 seconds of eager compilation before its late policy load correctly rejected the missing `/tmp/smid-runtime-policy.json`.
- Failure capture preserved the new serve log, early process-death detection avoided the remaining readiness wait, and teardown verified that no Vast instances remained active.

## Fail-fast correction

- Removed the stray shell argument and strengthened the generated policy fetch into an explicit bounded conditional.
- A failed download now exits with rc=73; an empty artifact exits with rc=74; only a non-empty partial file is atomically renamed into the authoritative runtime-policy path.
- Regression coverage now asserts the bounded conditional, both fail-fast exits, atomic rename, authoritative environment, and absence of the exact stray-argument pattern.
- Both CUDA constructors now parse, validate, and bind a configured runtime policy before hardware discovery or model-specialized code generation. A missing or malformed deployment policy therefore fails before expensive JIT work.

## Next experiment

Push the fail-fast control fix, repeat the same one-cell policy-backed L4 serve probe, and require policy-load telemetry plus successful health and chat paths. Do not widen the model-family serving batch until this exact deployment contract passes.
