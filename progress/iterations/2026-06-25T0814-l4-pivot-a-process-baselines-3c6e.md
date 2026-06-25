# l4-pivot-a-process-baselines
kind: iteration   agent: dipankar   ts: 2026-06-25T08:14:15Z
git_sha: afcdd1d
files: [crates/smid-bench/src/harness.rs:afcdd1d,crates/smid-bench/src/runner.rs:afcdd1d,crates/smid-cli/src/main.rs:afcdd1d,crates/smid-cli/src/vastai_provider.rs:afcdd1d,campaigns/l4-bench.yaml:afcdd1d]

# l4-pivot-a-process-baselines
kind: iteration   agent: dipankar   ts: 2026-06-25T00:00:00Z
git_sha: afcdd1d
files: [crates/smid-bench/src/harness.rs, crates/smid-bench/src/runner.rs, crates/smid-cli/src/main.rs, crates/smid-cli/src/vastai_provider.rs, crates/smid-cli/src/orchestrate_smoke.rs, campaigns/l4-bench.yaml]

## Summary

Root-caused the two prior L4 run failures (e778a670 + 948f80c8, both
"OK marker did not appear within 1500s; capture: absent | onstart.log:
absent", ~$1.85 spent): the onstart launched vLLM/SGLang/TRT-LLM via
`docker run --gpus all`, but vast.ai disables Docker-in-Docker (only
-e/-h/-p; no --privileged, no docker.sock mount — recorded in memory
vastai-disables-docker-in-docker). So the baselines could never come up
and the box ran to the (old, pre-Phase-0) 1500s wall.

Fix = pivot A (operator-approved): pip-install vLLM + SGLang into two
isolated venvs (incompatible torch pins -> separate venvs mandatory),
launch as background processes sharing the H100 with smid. TRT-LLM
deferred (not pip-installable). So the Phase-1 exit-bar's ">=1.5x TRT-LLM"
claim is NOT measurable yet — only vLLM + SGLang ratios.

## Changes (commit afcdd1d)

- harness: LaunchSpec enum { Docker (run_cpu/Phase-3), Process (L4) }.
  Baseline::vllm/sglang(model_id) -> Process{venv, cmd, port 9801/9802}.
  trt_llm/llama_cpp* retained as Docker.
- runner: start_baseline_process / stop_baseline_process; run_benchmark
  dispatches on LaunchSpec; require_real fail-hard covers BOTH arms
  (spawn failure or health-timeout -> bail, no synthetic). Measurement
  loop (streaming + MMLU + p50) reused unchanged.
- cli: cmd_bench --model-id (Option, falls back to embedded model_name);
  JobContext.model_id (HF id) populated from job.model, exported as
  SMID_MODEL_ID. L4 onstart arm = `&&`-chained venv-install + `smid bench
  --baselines vllm,sglang --model-id "$SMID_MODEL_ID"`. disk_gb 16->200
  for L4 only (two ~7GB venvs + ~15GB HF cache + model.smid + JIT PTX).
- campaigns/l4-bench.yaml: docs + tag bench:process_baselines updated;
  ceilings unchanged.

## Verification (no-spend)

- cargo test --workspace --no-fail-fast: green (l4_onstart test now
  asserts --baselines vllm,sglang, --model-id, venv pip-install lines,
  export SMID_MODEL_ID, fail_capture trap).
- cargo build -p smid-cli -p smid-bench: clean.
- clippy on touched files: no new warnings (pre-existing never_loop in
  smid-dispatcher + smid-codegen-cpu zero-op lint are on HEAD, untouched).
- `smid orchestrate --campaign campaigns/l4-bench.yaml --dry-run`: parses,
  2 jobs.

## NOT done (gated)

- Live re-run is a SEPARATE re-approval gate (bright line #4). Requires:
  rebuild + reupload smid binary (new blake3 -> new smid_binary_key),
  then `smid orchestrate --campaign campaigns/l4-bench.yaml --confirm-spend`.
- FLAGGED LIVE-RUN RISK (not fixed — deferred to operator decision at the
  gate): `nvidia/cuda:12.6.0-devel-ubuntu22.04` is Ubuntu-22.04-based and
  likely does NOT ship `python3-venv`/`python3-pip`, so `python3 -m venv`
  in the L4 onstart may fail with "ensurepip not available" -> immediate
  .FAIL on the first paid run. Options: (a) prepend
  `apt-get update && apt-get install -y python3-venv python3-pip` to the
  L4 onstart arm; (b) switch container_image to a python-rich CUDA image
  (e.g. pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel). Recommend (a) —
  smallest change, keeps the CUDA 12.6 devel toolchain for JIT PTX.
- The "capture: absent | onstart.log: absent" symptom on the prior failed
  runs is NOT fully explained by pivot A alone — the FAIL-path capture is
  supposed to work (CLAUDE.md Next). Worth confirming on the first re-run
  that fail_capture actually uploads before trusting the rest.
- Credential rotation (vast.ai token + B2 app key) still pending.
