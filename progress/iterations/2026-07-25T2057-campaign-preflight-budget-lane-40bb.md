# campaign-preflight-budget-lane
kind: iteration   agent: codex   ts: 2026-07-25T20:57:32Z
git_sha: c8f72bb
files: [campaigns/l4-bench.yaml,crates/smid-cli/src/main.rs,crates/smid-cli/src/vastai_provider.rs,crates/smid-orchestrate/src/campaign.rs]

## Change

- Imported the rullur Vast.ai/Backblaze settings into gitignored mode-0600 local adapters and mapped them to smid variable names.
- Located the private `smid-test` bucket, selected it for smid, and confirmed the checked-in L4 binary/model artifacts exist.
- Raised the L4 guards to $10/job and $60/session; the current two-job matrix remains effectively capped at $20.
- Made `campaign.bucket` select the live S3 bucket and added host-side binary/model HEAD checks before any provider search or provisioning.
- Corrected on-demand pricing so the campaign hourly guard is used; SKU spot recommendations now clamp only bid/spot requests.

## Why

The copied defaults pointed at `rullur-bench`, which has no smid artifacts, while `campaign.bucket: smid-test` was silently ignored. That could rent a GPU before discovering missing inputs. Raising the YAML guard alone was also ineffective because the H100 $2.50 spot recommendation incorrectly filtered the on-demand lane.

## Verify

- Read-only account inventory: Vast API authorized; 0 active instances and 0 persistent volumes.
- Read-only storage inventory: `smid-test` visible; 65 content-addressed artifacts; both campaign keys present.
- Exact read-only on-demand search: 2 compatible H100 SXM offers; cheapest observed $2.8022/hour.
- `cargo fmt -- --check`
- `cargo check --workspace`
- `cargo clippy --workspace --all-targets --message-format short -- -D warnings`
- `cargo test --workspace` — 380 passed, 0 failed, 1 ignored
- L4 dry-run — 2 jobs, $10/job, $60/session, on-demand, no volume, no provisioning

No paid-compute or mutating provider call was made.

## Next

After explicit approval of the exact paid envelope, run the two-job L4 campaign on verified 1x H100 SXM on-demand capacity. Current observed price is $2.8022/hour, one-hour wall per job, approximately $5.61 if both jobs consume the full hour; hard aggregate per-job ceiling is $20. Monitor heartbeats/logs and guarantee teardown after every outcome.
