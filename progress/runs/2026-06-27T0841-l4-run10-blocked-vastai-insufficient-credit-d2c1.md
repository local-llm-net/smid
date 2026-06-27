# l4-run10-blocked-vastai-insufficient-credit
kind: run   agent: dipankar   ts: 2026-06-27T08:41:59Z
run_id: f92bcedc
git_sha: c660cf6

# L4 · l4-bench-diag · Blocked (vast.ai out of credit — $0.00, not our code)

- run_id: `f92bcedc-cc53-40f7-98d4-1bbad765adc8`
- spend_usd: 0.0000

## Outcome
BLOCKED — not a smid/onstart failure. create_instance returned
400 `{"error":"insufficient_credit"}`. No instance allocated, no leak,
$0 spent. The corrected SGLang stack (sgl-kernel 0.1.0 etc.) + binary
80189a63 (VRAM cap + 180s health) are staged and READY but unrun.

## Next
OPERATOR ACTION REQUIRED: top up the vast.ai account
(https://cloud.vast.ai → billing). Once credited, re-launch run #10
identically — no code change needed:
  smid orchestrate --campaign campaigns/l4-bench-diag.yaml \
    --binary-key artifacts/smid-binary/80/80189a634d1ed69fc5729e2897eef76324a6dbc0e0be9af0f97c31951f56c462 \
    --confirm-spend
This run can produce the first clean smid-vs-vLLM number (the Phase-1
headline). Cumulative L4 spend ~$17.6 of $40 session ceiling.
