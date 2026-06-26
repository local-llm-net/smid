# l4-run9-sgl-kernel-version-nonexistent
kind: run   agent: dipankar   ts: 2026-06-26T22:52:51Z
run_id: 8f38af1d
git_sha: 46bf4b0

# L4 · l4-bench-diag · Failed (cheap — $0.13, SGLang pin wrong)

- run_id: `8f38af1d-47e0-4df9-8e2d-82d4e66aec38`
- instance_id: `42761321`
- spend_usd: 0.1257
- layer: L4

## Outcome
Failed FAST + CHEAP ($0.13) — the SGLang venv install aborted at pip
resolution before any download, because `sgl-kernel==0.0.3.post1` DOES NOT
EXIST on PyPI. Earliest published sgl-kernel is 0.1.0. My pin (reconstructed
from the `>=0.0.2.post8` floor in run #8's error after the research agent
died on a rate-limit) was a non-existent version string. The `&&` chain
failed at the first venv → seconds, no GPU work, fail-hard + capture worked.

## What this run still confirmed
- The vLLM venv built clean AGAIN (vllm-0.6.6 + transformers... resolved;
  the Successfully-installed line is present BEFORE the sglang error).
  NOTE: vLLM venv here resolved transformers-4.57.6 + torch-2.5.1 under the
  <5.0 cap — proven working in run #8.
- Pre-apt .STARTED + apt timeout + model fetch ($0.13 total) all fine.
- Binary 80189a63 (VRAM cap + 180s health) never got exercised — the run
  died in the SGLang install, upstream of smid bench.

## Root cause + fix
pip's error enumerated the REAL sgl-kernel versions: 0.1.0 ... 0.3.21
(no 0.0.x). SGLang 0.4.1's setup floor is `>=0.0.2.post8` but the actual
published companion is in the 0.1.x line. Need the real version that pairs
with sglang 0.4.1 + torch 2.4. Authoritative list now captured.

## Next
Operator decision: re-pin sgl-kernel to a REAL version (research the
sglang-0.4.1 ↔ sgl-kernel pairing from the real list), OR drop sglang for
a vLLM-only first number (binary 80189a63 already has the OOM+health fixes,
so vLLM-only would yield the Phase-1 headline immediately). Onstart-only
re-pin = no cross-compile. Cumulative L4 spend ~$17.6.
