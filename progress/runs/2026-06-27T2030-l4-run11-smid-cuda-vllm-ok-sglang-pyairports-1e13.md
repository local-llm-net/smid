# l4-run11-smid-cuda-vllm-ok-sglang-pyairports
kind: run   agent: dipankar   ts: 2026-06-27T20:30:35Z
run_id: cb69c2c8
git_sha: dd257db

# L4 · l4-bench-diag · Failed ($0.75) — but smid+vLLM both WORKED; SGLang one dep short

- run_id: `cb69c2c8-03a2-4175-bcbf-fe220ebc78c0`
- instance_id: `42897554`
- spend_usd: 0.7537

## Outcome
Failed only on SGLang — but this is the closest run yet, with THREE fixes
CONFIRMED working live:
1. VRAM cap WORKED: smid `engine compiled: cuda, 450 kernels` — NO OOM, NO
   CPU fallback (vs run #8 which OOM'd to CPU). smid runs on GPU.
2. 180s smid health WORKED: `smid server healthy on :3939 (engine compiled,
   GPU-resident)` — engine came up FIRST, before baselines.
3. vLLM WORKED end-to-end: healthy on :9801, 2 warm-up runs completed,
   measured. (transformers 4.48.3 fixed the AutoProcessor crash too.)
4. 5400s wall WORKED: both venvs installed, bench ran, $0.75 (fast host).

## The one remaining blocker: SGLang missing transitive dep `pyairports`
SGLang import chain now reaches outlines (AutoProcessor crash GONE), then:
`ModuleNotFoundError: No module named 'pyairports'` in
outlines/types/airports.py. outlines imports pyairports but the dep isn't
pulled by our pin set. Known outlines/airportsdata packaging gap. One-line
fix: add `pyairports` to the sglang venv install.

## Next
Add pyairports pin to the SGLang install (onstart-only, no cross-compile),
re-run. smid+vLLM are proven; this is the last layer before a clean
vLLM+SGLang+smid number. Cumulative L4 spend ~$20.6 of $40.
