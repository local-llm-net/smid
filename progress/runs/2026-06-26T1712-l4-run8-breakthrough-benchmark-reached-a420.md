# l4-run8-breakthrough-benchmark-reached
kind: run   agent: dipankar   ts: 2026-06-26T17:12:42Z
run_id: c6e937a9
git_sha: f1774ad

# L4 · l4-bench-diag · Failed (BREAKTHROUGH — first run to reach the benchmark)

- run_id: `c6e937a9-c19c-4eed-90f0-889143780e82`
- instance_id: `42706376`
- spend_usd: 1.4626
- layer: L4
- gpu: h100-sxm-80gb

## Outcome
Failed — BUT the first L4 run EVER to clear the prelude, build both venvs, and
execute the actual benchmark. The infrastructure arc is essentially closed.

## What worked (banked)
- Pre-apt .STARTED beacon (presigned PUT) + apt timeout: box reached the prelude
  cleanly, fast apt (~18s). The run-#7 zero-capture host-hang did NOT recur.
- transformers<5.0 in the vLLM venv: vLLM 0.6.6 built clean AND **served real
  requests** — chat completions + MMLU questions, all 200 OK, 2 warm-up runs,
  measured healthy on port 9801. The cap is VALIDATED for vLLM.
- Pivot-A process baselines: vLLM launched as a process, became healthy, was
  measured. The whole no-docker architecture works.
- Diagnosis machinery: both /tmp/smid-bench-{vllm,sglang}.log captured + smid
  engine OOM captured in onstart.log.

## Three findings (now benchmark-tuning class, not infrastructure)
1. **smid engine GPU OOM (the big one).** smid's CUDA engine compiles LAZILY
   (first /health at 15s fails — "running without live smid row"); by the time
   it compiles (15:12:32), a baseline is GPU-resident holding VRAM →
   `CUDA_ERROR_OUT_OF_MEMORY` → smid falls back to CPU reference. So smid's
   number, if any, is CPU — meaningless for the bf16+WMMA comparison. Root: the
   harness lets smid + a baseline contend for the same H100 VRAM. Fix is a
   bench-code change (eager smid compile + measure BEFORE any baseline spawns,
   or one-engine-resident-at-a-time) → needs Docker cross-compile + re-upload.
2. **SGLang import crash.** `sglang[all]==0.4.1` + `transformers<5.0` + flashinfer
   find-links resolved an INCOHERENT set: torch 2.5.1, a too-new sgl-kernel
   0.3.21 ("need torch>=2.11.0"), and a transformers missing AutoProcessor →
   `ImportError: cannot import name 'AutoProcessor'`. SGLang 0.4.1 needs a
   coherent pinned stack (specific transformers + sgl-kernel). vLLM doesn't.
3. **smid 15s /health pre-check** still fails (known, non-fatal) — related to
   finding 1 (lazy compile). An eager-compile fix addresses both.

## Why it FAILED
The harness fail-hards when a REQUESTED baseline won't come up. SGLang crashed
(finding 2) → health-timeout 600s → Error, no .OK. vLLM succeeded; smid ran
(on CPU). No final report numbers because the run aborted on SGLang.

## Next
Operator decision (spend): two offline fixes ready to prepare —
(a) smid-OOM: eager-compile-and-measure-smid-first in smid-bench (cross-compile);
(b) SGLang: pin a coherent stack OR drop sglang for a vLLM-only first number.
Re-run #9 (~$1.5-2) is the validation. Cumulative L4 spend ~$17.5.
