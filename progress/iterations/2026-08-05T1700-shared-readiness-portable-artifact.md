# shared-readiness-portable-artifact
kind: iteration   agent: root   ts: 2026-08-05T17:00:00Z
files: [campaigns/l4-bench-qwen7b-l4-policy.yaml]

## Change

Built and published the shared 600-second cold-model readiness implementation
from exact pushed source `36f42d8cdca18fcdd71a04a3b70df1f043dd0705`, then repinned the Qwen2.5-7B
L4 benchmark to that immutable worker.

## Verify

- Full release Smid CLI suite: 79 unit tests plus 2 integration tests passed.
- Release Clippy passed for all Smid CLI targets with warnings denied; format
  and diff checks passed.
- Binary: 32,377,720 bytes; SHA256
  `ef3f92c4edfa2fb45701101cd41dabf9228e2158af23449f8910648537d2e246`;
  ELF BuildID `6e3fb9540d3c3cffa2dc8c5b0d4420737143293a`; maximum required glibc
  `2.30`.
- Uploaded key:
  `artifacts/smid-binary/a0/a0bb4f0af2c74f76984f7ecca152b910f74eb563eb8e5c28ee7196b13972904e`.

## Next

Run the exact-artifact preflight and relaunch the single acceptance-qualified
L4 cell. Treat a gate miss as retained measurement evidence and a worker error
as another implementation/control-plane bug to fix before widening the batch.
