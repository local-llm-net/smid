# portable-l2-v2-artifact
kind: iteration   agent: codex   ts: 2026-07-27T22:33:40Z
git_sha: 41d2f3e
files: [dist/smid, campaigns/l2-real.yaml]

## Change

Build the exact pushed L2 fingerprint-v2 release in the digest-pinned Debian
Bullseye builder, upload the 32,101,544-byte stripped binary content-addressed
to:
`artifacts/smid-binary/07/072ed1370b579d2423234ded83e5974d4f945b9158c012af9c88d5f727517ec6`,
and pin the L2 campaign to that object.

## Verify

- The published ELF requires at most GLIBC 2.30, below the Ubuntu 22.04
  campaign image's GLIBC 2.35; the native-host build's GLIBC 2.39 dependency
  was not published.
- The portable artifact itself passed all 14/14 local L2 cases.
- Offline planning produced exactly one spot L2 job.
- Read-only preflight found the exact artifact in bucket `smid-test`.
- Vast reported zero active instances, zero smid-labelled instances, and zero
  account volumes.
- Five compatible spot offers were available; cheapest was $0.0422/hour.
- Projected full-wall spend was $0.01 under the hard $0.30 job ceiling.
- No instance or persistent volume was provisioned.

## Next

With fresh explicit approval, run this exact strict-CUDA L2 artifact. Continue
locally by auditing model-family coverage and deployment portability, and
reclaim the cold dev-profile build cache after the checkpoint is pushed.
