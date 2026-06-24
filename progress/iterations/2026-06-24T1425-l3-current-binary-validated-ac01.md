# l3-current-binary-validated
kind: iteration   agent: lead   ts: 2026-06-24T14:25:11Z
run_id: f6e2de55-ff2e-42ef-a8fb-1d7e4c19f9cf
git_sha: 16dc332
files: [campaigns/l3-serve.yaml,crates/smid-cli/src/main.rs:1011]

## Change

Re-validated the L3 serve path against the **current** binary + a freshly
compiled model, replacing the staged matched pair (1990c862 +
a9587862) that the prior L3 run validated.

- cli (b34c851): the L3 chat-completion probe now uses `curl -fsS`
  and `exit 3`s on HTTP error, so a 500 from /v1/chat/completions
  fails the run loudly instead of masquerading as Success.
- Rebuilt the smid CLI binary via scripts/build-linux-docker.sh
  (rust:1.85-bullseye, glibc 2.31) → content-addressed
  artifacts/smid-binary/bc/bc2a3104… (current HEAD incl. the -f fix
  + all device-chain/fusion code; L3 runs the flag-off + bf16-matmul
  path).
- Compiled SmolLM2-135M-Instruct with that binary inside
  nvidia/cuda:12.6.0-devel-ubuntu22.04 (new scripts/compile-model-docker.sh:
  curl the public HF checkpoint on the host, then nvcc→cubin for sm_80
  in-container — no GPU needed for cubin, no vast.ai spend for compile).
  Cubin embedded (2.2M, nvcc 12.6.20) →
  artifacts/model-weights/80/8021a13f… (model.smid 273847425 bytes).
- Repointed campaigns/l3-serve.yaml at the new keys.

## Why

The prior L3 run validated the serve path as-of the staged snapshot, not
current HEAD. "Tighten L3 (current binary) first" — chosen ahead of L4
prep — so the headline benchmark (L4) rests on a serve path proven
against current code, not a weeks-old staged pair.

## Verify

Live L3 run f6e2de55, instance 42375260, **Success — $0.0305 — 128s**
(cheaper than the staged-pair run's $0.1241). serve.log confirms the
current path end-to-end:

- mmap'd .smid binary (273847425 B, matches uploaded model);
  loaded tokenizer from binary (2104556 B = tokenizer.json); chat
  template loaded (368 chars);
- bf16-matmul: promoting 211 of 211 weighted matmuls;
- engine compiled: cuda, 482 kernels loaded (the sm_80 cubin built
  with nvcc 12.6.20 loaded all symbols on the a100);
- /health up after 39s; strict chat probe (-f) returned a real
  coherent response ("…I'm a helpful AI assistant, designed to assist
  with a wide range of topics…", finish_reason=length, 32 tokens).
  Because the probe now uses -fsS, a 500 would have exit-3'd to .FAIL;
  we got .OK → the response was genuinely 2xx. The -f fix is validated
  working, not just compiled.

## Next

- **Telemetry id-split bug discovered (root-causes the deferred
  onstart.log mystery).** cmd_orchestrate generates a run_id (fbde1c46)
  used for $SMID_RUN_ID/.OK/logs AND (bug) identity.smid_git_sha;
  orchestrator::run_job generates a SECOND run_id (f6e2de55) used for
  telemetry/report/onstart-fetch. Consequences: (1) every telemetry
  record's git_sha is a fresh uuid, not the real smid git sha — breaks
  `smid telemetry triage` run→commit correlation; (2) onstart.log
  fetch 404s (box writes under $SMID_RUN_ID=fbde1c46, fetch looks
  under run_id=f6e2de55) → "not captured". The prior session's B2-
  lifecycle diagnosis was WRONG; the dual-uuid is the cause. Fix:
  thread one run_id through run_job + set smid_git_sha to the real
  `git rev-parse HEAD`. Orchestrator internals — iterate freely.
- Then tee up L4 (release-gated, bright line #4 — ask before running):
  fill l4-bench.yaml placeholder keys (the H100 binary needs a fresh
  Docker build for sm_80+; the Llama-3.1-8B model needs compile), and
  get explicit operator approval before any L4 spend.
