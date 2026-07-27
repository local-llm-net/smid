# masked-wmma-l1-artifact
kind: iteration   agent: codex   ts: 2026-07-27T13:08:11Z
git_sha: 98ae3ca
files: [target/release/smid, campaigns/l1-real.yaml]

## Change

Build and upload the 41,989,896-byte release containing exact-size masked WMMA
output stores, then pin L1 to:
`artifacts/smid-binary/6d/6d03628ea94a16b54857f3a15a0a08b45512649361fb8ba79a4791afc353f7b8`.

## Verify

- The strict six-tag release slice selected 13 cases and passed all 13 locally.
- Offline campaign planning produced exactly one selected L1 job.
- Read-only preflight found the exact binary in bucket `smid-test`.
- Vast reported one active account instance but zero smid-labelled instances;
  the unrelated instance was left untouched.
- No persistent account volumes were present or configured for the campaign.
- Five compatible spot offers were available; the cheapest was $0.0304/hour.
- Projected full-wall spend was $0.01 under the hard $0.20 selected-plan
  ceiling.
- No instance was provisioned.

## Next

With fresh explicit approval, execute the strict six-tag CUDA slice on a
compatible spot GPU. Otherwise continue offline with reusable CUDA device
output buffers so decode projections do not pay allocator overhead even after
the padded WMMA allocations have been removed.
