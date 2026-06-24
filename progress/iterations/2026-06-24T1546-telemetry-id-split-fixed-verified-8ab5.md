# telemetry-id-split-fixed-verified
kind: iteration   agent: lead   ts: 2026-06-24T15:46:13Z
run_id: 8ceef7e1-e7a1-4a8f-b178-d29353bada3b
git_sha: 9890846
files: [crates/smid-orchestrate/src/orchestrator.rs:151,crates/smid-cli/src/main.rs:894]

## Change

Fixed the telemetry id-split + git_sha=run_id regression (commit 9890846)
and verified it live.

- run_job now takes the run_id from the caller, so the box's
  $SMID_RUN_ID and the telemetry/report/onstart-fetch share ONE id
  (previously run_job minted a second uuid, splitting every run's
  artifacts across two ids).
- identity.smid_git_sha is now the real `git rev-parse --short HEAD`
  (current_smid_git_sha helper), not the run_id uuid.
- Rebuilt the binary (7eb4057f, glibc 2.31), repointed l3-serve.yaml.

## Why

This root-causes the "onstart.log not captured" mystery deferred across
the last two sessions. The prior diagnosis (B2 lifecycle on logs/ keys)
was WRONG: the real cause was the dual-uuid — the box wrote onstart.log
under $SMID_RUN_ID=fbde1c46 while the orchestrator fetched under its own
run_id=f6e2de55 → 404 → "not captured". The same bug put a fresh uuid in
every telemetry record's git_sha, breaking `smid telemetry triage`
run->commit correlation.

## Verify

Confirmation L3 run 8ceef7e1, instance 42393300, **Success — $0.0257**
(cheapest L3 yet). All three fix signals confirmed against the live run:

- SINGLE ID: header run_id == success run == telemetry.run_id ==
  $SMID_RUN_ID == 8ceef7e1. telemetry.json, report.md, AND
  logs/onstart.log all under runs/8ceef7e1… (previously split across
  fbde1c46 + f6e2de55).
- REAL GIT SHA: report.md `git_sha: 9890846` and telemetry
  `smid_git_sha = 9890846` — the actual short sha of the fix commit
  (previously a uuid like fbde1c46).
- ONSTART.LOG CAPTURED: report.md now embeds the full success-path
  onstart.log (9893 B vs the prior 897 B "not captured" report) — the
  deferred success-path capture works for the first time.

Unit: happy_path test asserts stored.run_id (caller's) AND
stored.smid_git_sha (identity's) come from distinct sources, locking
both. 45 orchestrate tests + full workspace green.

## Next

The deferred onstart.log success-path capture is CLOSED. Telemetry
triage can now correlate runs to commits. Remaining for Phase-1 exit:
L4 (release-gated, bright line #4) — needs operator approval + the
l4-bench.yaml placeholder keys filled (H100 binary build + Llama-3.1-8B
compile). Ask before running.
