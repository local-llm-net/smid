# l4-run14-smid-clean-but-holds-67gb-vllm-cant-load
kind: run   agent: dipankar   ts: 2026-06-28T11:59:44Z
run_id: 6ebcf563
git_sha: ce80206

# L4 · l4-bench-diag · Failed — but the REAL root cause is now exposed

- run_id: `6ebcf563-08c7-45c6-9834-a949dd6f3180`
- instance_id: `42915927`
- spend_usd: 0.6548

## What the reorder PROVED
smid measured FIRST on a pristine GPU ran CLEAN: engine compiled cuda,
GPU-resident, measured + MMLU with **0 OUT_OF_MEMORY lines** (vs run #13's
flood). The smid-measured-first fix works. smid's own number is valid this
run — but NOT surfaced, because the run aborted before report.md (which
needs .OK).

## The REAL root cause (vLLM log smoking gun)
After smid measured, vLLM spawned and OOM'd at load:
  "GPU 0 total 79.19 GiB, of which 23.69 MiB free.
   Process(smid) has 67.57 GiB in use. Process(vllm) has 11.57 GiB."
**smid holds 67.57 GiB resident for a 7B model (~15 GB weights).** smid's
runtime over-allocates ~4.5x the model size and never frees it — so it
cannot co-reside with ANY baseline on one 80 GB H100. This is the same
bug behind run #13 (smid needed >48 GB, OOM'd under vLLM's 32) seen from
the other side. The VRAM cap on baselines can't help — smid itself eats
the whole card.

## Implication
Two stacks measured cleanly across runs (#13 vLLM: 136 tok/s MMLU 70;
#14 smid: clean, alone) but NEVER in one .OK report, because they can't
share the GPU. To get one report we need EITHER (a) smid to free/cap its
VRAM (real runtime bug — engine-API work, ask operator), OR (b) tear the
smid server DOWN before spawning baselines + have the harness persist
smid's already-measured RunResult into the report (bench-code: measure
smid, stop smid, run baselines, emit combined report). (b) is the
same-SKU-sequential design taken to completion and needs no smid-runtime
change.

## Next
Operator decision. Cumulative L4 spend ~$22.5 of $40. smid+vLLM both
proven measurable; only the shared-GPU report assembly remains.
