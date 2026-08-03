# Vast startup control

## Live evidence

- The bounded L4 startup canary `b6675208-3b84-44ba-80f2-ba7002edfca1` rented instance `46736138` on offer `36579965` and stopped at `$0.0127`.
- Its L0 wall cap expired after 60 seconds with no `.STARTED`, `.OK`, `.FAIL`, capture, or onstart log. Only the host-written report and telemetry exist in `smid-test`.
- Teardown was verified immediately afterward: the account had zero Smid-labelled instances. No persistent volume was configured or touched.
- This short run is not enough to quarantine offer `36579965`: a multi-gigabyte CUDA image can legitimately need longer than 60 seconds to reach user onstart.

## Control-plane changes

- Centralized gzip/base64 compaction in the provider so every onstart factory receives the same size guard.
- Added an outer presigned-PUT beacon before decompression. A future `.STARTED` containing `wrapper-started` proves Vast invoked the command even if decode or shell execution fails.
- Switched from the legacy proxy SSH alias to Vast's documented `ssh_direct` runtime and restricted marketplace bundles to exactly one GPU.
- Raised L0's diagnostic allowance from 60 seconds / `$0.02` to 300 seconds / `$0.10`; it remains well below L1.
- Made dollar limits active cancellation deadlines, not post-run accounting. The guard now uses the tighter concrete-job/session allowance and terminates the instance when it expires.
- Moved the spend-clock boundary to contract creation so provisioning and image-pull delay count toward actual campaign cost.

## Validation

- Focused CLI/orchestrator/client suites pass, including a sleeping-runner test that is cancelled and torn down by the active spend guard.
- Strict clippy and formatting checks pass for the touched crates.
- Vast's current API documents `onstart` for SSH/Jupyter runtypes and recommends direct SSH: https://docs.vast.ai/api-reference/creating-instances-with-api

## Next experiment

Rebuild and pin the portable binary, then rerun one L4 canary on the same unquarantined offer if still available. The longer window plus outer beacon will distinguish slow image startup, wrapper failure, and a provider command that never executes. Resume the larger H100/L4 confidence batch only after that canary reaches its component smoke terminal marker.
