# vllm-ninja-readiness
kind: iteration   agent: root   ts: 2026-08-06T09:10:00Z
files: [crates/smid-cli/src/main.rs]

## Change

Added `ninja-build` to the bounded L4 worker prerequisites after current vLLM
advanced beyond Python extension compilation, loaded Qwen2.5-7B, completed
TorchInductor transformation, and captured all 35 CUDA graphs before its final
generated build invoked a missing `ninja` executable.

## Evidence

- Run `00425233-e9d8-404f-90cf-ddb7bc88d7f9` reproduced Smid at 15.92 tok/s
  and MMLU 100.00 with full CUDA/model readiness.
- vLLM no longer reported `Python.h`; it reached 35/35 CUDA graph capture and
  then failed with `FileNotFoundError: [Errno 2] No such file or directory:
  'ninja'`.
- The new process-liveness check detected exit status 1 immediately, retained
  the logs, emitted no synthetic rows, and reduced spend from the comparable
  $0.1451 timeout run to $0.1049.
- The generated-script regression contract now requires venv, pip, Python
  headers, and Ninja together.

## Next

Publish the worker prerequisite fix and repeat the paired L4 cell. vLLM has
now crossed model loading, TorchInductor, and CUDA graph capture, so the next
expected boundary is healthy service followed by measured rows.
