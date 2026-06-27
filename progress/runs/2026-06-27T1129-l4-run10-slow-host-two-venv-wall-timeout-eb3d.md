# l4-run10-slow-host-two-venv-wall-timeout
kind: run   agent: dipankar   ts: 2026-06-27T11:29:31Z
run_id: eea0dbe1
git_sha: c660cf6

# L4 · l4-bench-diag · Failed (slow host + heavy two-venv install blew the 3600s wall)

- run_id: `eea0dbe1-7d33-4f68-8696-46f05e1ece3d`
- instance_id: `42836323`
- spend_usd: 2.2069

## Outcome
Failed — full 3600s wall, $2.21, no leak. NOT a pin error this time: the
corrected SGLang stack (sgl-kernel 0.1.0 etc.) RESOLVED cleanly — the log
shows the install got past vLLM into SGLang's extras (opencv/websockets)
with no version conflict. The 0.1.0 fix worked at resolution level.

## Root cause: NEW failure mode — install too heavy for the wall on a slow host
- Box was SLOW: 15 GB model fetch took ~6 min (09:35:56→09:42:08) vs ~2.5 min
  in run #8. Everything ~2x slower on this spot host.
- Two full venvs each pull their own multi-GB CUDA torch stack: vLLM venv
  ~6 GB (torch 2.5 + cudnn 665MB) + SGLang venv ~6 GB (torch 2.4 + flashinfer
  1.3 GB + sgl-kernel + opencv) ≈ 12 GB of wheels BEFORE the bench starts.
- On a slow host that ~12 GB install + smid bench exceeds 3600s. `Successfully
  installed` count = 0 in the final snapshot; it never reached `smid bench`.
- Binary 80189a63 (VRAM cap + 180s health) STILL never exercised — died in
  install again, upstream of the bench.

## Implication
SGLang isn't broken anymore — it's just EXPENSIVE (the second venv ~doubles
install time/size). vLLM-only would skip ~6 GB (flashinfer 1.3GB, 2nd torch,
sgl-kernel, opencv), finish in ~8 min even on a slow host, and leave 45+ min
for the bench → the headline smid-vs-vLLM number.

## Next
Operator decision (reframed): vLLM-only for the first number (drop the heavy
2nd venv), OR keep both + raise the L4 wall / add an idempotent venv cache.
Cumulative L4 spend ~$19.8 of $40 ceiling.
