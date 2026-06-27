# l4-run12-pyairports-installed-but-outlines-still-fails
kind: run   agent: dipankar   ts: 2026-06-27T21:37:18Z
run_id: 5fec6cce
git_sha: 35e2ef9

# L4 · l4-bench-diag · Failed — pyairports installed but outlines STILL can't import it

- run_id: `5fec6cce-8005-4a6d-9d3f-4338a7100a1c`
- instance_id: (see log)
- spend_usd: see /tmp/l4-run12.log

## Outcome
Failed on SGLang AGAIN — but smid+vLLM PERFECT again (smid CUDA engine,
GPU-resident, vLLM healthy + 2 warm-up runs). 5400s wall fine, both venvs
installed. SGLang is the ONLY blocker, 4th run running.

## The pyairports trap (confirmed)
`pyairports==0.0.1` WAS pip-installed into the sglang venv (Building wheel
for pyairports / Successfully built / pyairports-0.0.1 in the installed
set). YET outlines 0.0.46 still raises `ModuleNotFoundError: No module
named 'pyairports'` at outlines/types/airports.py:
  `from pyairports.airports import AIRPORT_LIST`
The PyPI `pyairports` 0.0.1 does NOT provide the `pyairports.airports`
submodule outlines expects — wrong/empty package. This is a known outlines
0.0.46 packaging bug. Adding the pip name doesn't fix it; needs either a
different outlines version (whose airports.py doesn't do this import) or
the specific pyairports fork that exposes AIRPORT_LIST.

## The pattern
SGLang 0.4.1's transitive dep hell has now cost 4 runs (#9 sgl-kernel
phantom, #11 + #12 pyairports/outlines). smid+vLLM measure cleanly EVERY
time. The smid-vs-vLLM headline number is fully unblocked; only the
vLLM+SGLang three-way is gated on outlines packaging.

## Next
Operator decision: (a) drop SGLang -> get the smid-vs-vLLM number NOW
(everything else proven); (b) one more SGLang attempt with outlines==0.1.x
or the pyairports fork; (c) pause. Cumulative L4 spend ~$21+ of $40.
