# l4-run7-zero-capture-host-hang
kind: run   agent: dipankar   ts: 2026-06-26T14:13:18Z
run_id: bcb3c84a
git_sha: 7e80efe

# L4 · l4-bench-diag · Failed

- run_id: `bcb3c84a-305f-481b-a42e-de83008d7518`
- instance_id: `42696628`
- spend_usd: 2.4200
- layer: L4
- gpu: h100-sxm-80gb

## Outcome
Failed

## Failure reason
Full 3600s wall, ZERO capture — no .STARTED beacon, no onstart.log (only the
orchestrator-written report.md + telemetry.json). instance alive_s=3610,
preempted=false, no leak. The .STARTED beacon fires right after the apt-get
install awscli prelude, which is IDENTICAL between run #6 and #7 (the 748dc63
hardening only touched downstream model-fetch + venv-install). So the box never
got past the prelude — most likely apt-get hung (no timeout on it), upstream of
the awscli that would log it. Cannot confirm offline (no log). Second
consecutive host-level failure (#6 container-restart, #7 zero-capture), $4.18
combined; the transformers<5.0 fix remains UNVALIDATED live. STOP + surface.

## Next
Operator decision: (a) harden prelude — bound apt-get with timeout + a
host-minted presigned-PUT .STARTED beacon written by raw curl BEFORE apt, so a
prelude hang is provable; (b) plain retry (host flakiness may not recur);
(c) pause L4. Do NOT auto-launch #8.
