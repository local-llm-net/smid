# l4-qwen-prep-and-launch
kind: iteration   agent: dipankar   ts: 2026-06-24T20:00:52Z
run_id: e778a670-1993-4789-962c-b370dcf0a3f6
files: [campaigns/l4-bench.yaml:92449fa,scripts/compile-model-docker.sh:92449fa]

## Summary

L4 (Phase-1 exit-bar) prep complete + live run LAUNCHED (operator-approved,
bright line #4). Switched the headline model to Qwen/Qwen2.5-7B-Instruct
(open, no HF token; Llama-3.1-8B deferred). Compiled + uploaded the model,
filled l4-bench.yaml, dry-run passes, committed (92449fa).

## Key finding (corrects earlier speculation)

Traced the matmul throughput path end-to-end and corrected a misdiagnosis.
The earlier "sm_90 tile-DB gap = L4 throughput risk" theory was WRONG on two
levels (recorded in memory `autotune-tile-db-is-telemetry-only`):

1. `cublaslt::select_backend` / `MatmulBackend::CublasLt` is DEAD CODE —
   no consumers; runtime `KernelEntry` has no CublasLt variant.
2. `tile_db.lookup` IS called at compile (main.rs:2166) but only feeds a
   `tracing::info` log — the cfg is never passed to the emitter. So adding
   Qwen tile entries is a no-op.

The ACTUAL runtime path: `Engine::from_binary` extracts IR + bf16 weights
from the .smid and RE-JITs PTX at load time via `compile_cuda_with_weights`
(engine.rs:403). Under `SMID_BF16_MATMUL=1` it promotes weighted matmuls
(n*k>=100k) to bf16-weights and emits the WMMA tensor-core `_tc` companion
for 16-aligned nodes. The .smid's AOT-embedded cubin (naive f32, because
ingest hardcodes every MatMul to F32,F32,F32 — so the bf16-weight +
tensorcore codegen branches never fire from a normal AOT compile) is
UNUSED at runtime. Qwen's dims (3584/18944/152064, head_dim 128) are all
16-aligned -> tensor cores engage. Same JIT+WMMA path L3 validated on
SmolLM2 (run 8ceef7e1).

Caveat: runtime JIT arch is hardcoded `sm_80` (engine.rs:514), so on H100
smid runs sm_80 PTX (forward-compatible, correct) and does NOT use sm_90
features. A tuning lever for later, but unvalidated — left at sm_80 for
this run (the L3-validated setting).

## Genuine L4 risk

The real Phase-1 thesis test: can smid's basic WMMA 16x16x16 GEMM +
megakernel fusion beat TRT-LLM >=1.5x on chat-mixed / long-context-decode
at exact quality? TRT-LLM uses cuBLASLt + sm_90 kernels + paged KV +
continuous batching. Answerable only by running. Correctness low-risk (same
path L3 validated); watch k=18944 accumulation tolerance drift.

## Run

- `smid orchestrate --campaign campaigns/l4-bench.yaml --confirm-spend`
- run_id: e778a670-1993-4789-962c-b370dcf0a3f6
- 2 jobs: chat-mixed + long-context-decode, h100-sxm-80gb, on-demand,
  $5/job $40/session, 3600s wall/job.
- Model: artifacts/model-weights/2d/2d47212e2a6078bd8feaee95f24ddbebae7da026e72e16a5c1927436acc277ee (15.24 GB)
- Binary: artifacts/smid-binary/7e/7eb4057f...e53ae35644 (current, matches l3-serve)
- runtime_env: SMID_BF16_MATMUL=1, SMID_FUSED_MATMUL=1, SMID_DEVICE_ACTIVATIONS=1

Result pending (monitoring).

## UPDATE — L4 FAILED (both jobs), $1.85, zero capture. Root cause found.

Both jobs failed identically: `.OK` never appeared within 1500s,
`capture: absent | onstart.log: absent`. Box uploaded only orchestrator-written
`report.md` + `telemetry.json` — the box itself produced NOTHING. No leaked
instances (vastai-orphans: 0; orchestrator tore both down).

**Root cause (hard finding, memory `l4-onstart-is-a-stub`):** `orchestrate_onstart_script`
(main.rs:1009-1056) `layer_cmd` match handles only L0|L1|L2|L3. The `other =>`
arm catches **L4** and does an early `return` of a bare 3-line stub
(`echo "unsupported layer L4..." >&2; exit 2`) with NO `fail_capture` trap, NO
awscli, NO `.OK`/`.FAIL`, NO onstart.log upload, and doesn't even curl the
binary/model. So an L4 box echoes an error to the vast.ai console and exits
~instantly; the orchestrator polls the already-dead box for `max_wait` →
"capture: absent".

**Aggravating bug (main.rs:874):** `max_wait: campaign.max_wall_s.min(1500)`
hard-clamps the poll to 1500s regardless of L4's `max_wall_s=3600` (layer cap
7200). Even a working L4 box (15GB Qwen download + 3 baseline container pulls +
JIT + bench) would be killed at 1500s.

**The pieces to fix it EXIST (bounded, not greenfield):**
- `TestLayer::L4` is a real variant (smid-orchestrate/src/layer.rs:25), default
  layer, budget $10 / wall 7200s.
- `smid bench --binary <x> --baselines vllm,sglang,trt-llm --workload <w>
  --target <sku>` CLI exists + wired (cmd_bench, main.rs:2523) — spawns smid
  server, parses baselines/workloads/repro-protocol, runs harness.
- The onstart prelude already curls model to /tmp/model.smid (main.rs:1154-1158)
  + binary to /usr/local/bin/smid, with .OK/.FAIL/fail_capture machinery.
- An L4 arm just invokes `smid bench ...` inside `layer_cmd` (thread workload +
  target via JobContext/env), reusing the existing trap. Plus fix `min(1500)`.

**Lesson:** `--dry-run` only validates parse + the job matrix, NOT that the
layer has an onstart handler. The l4-bench.yaml header itself says "DRAFT — NOT
YET RELEASE-GATED FOR RUNNING". The $1.85 was spent provisioning H100s that ran
a 3-line error stub. Do NOT re-run L4 until the L4 arm + clamp are implemented
AND the bench harness is validated at low cost (the harness has never run on a
real H100 — expect baseline-container-pull / launch / sweep gaps to surface).
