# current-fair-vllm-l4-baseline
kind: iteration   agent: codex   ts: 2026-07-28T09:14:35Z
git_sha: 1b4d8ca
files: [crates/smid-bench/src/harness.rs:64,crates/smid-cli/src/main.rs:1419,crates/smid-cli/src/main.rs:4830,campaigns/l4-bench.yaml:21]

## Change

- Refresh the L4 comparison baseline from December-2024 vLLM 0.6.6 to current immutable vLLM 0.25.1.
- Install it through pinned uv 0.11.31 with driver-aware `--torch-backend=auto`, a 1,500-second SIGKILL bound, import/version verification, and versioned persistent-cache readiness markers.
- Remove the obsolete 40% vLLM/SGLang memory caps. Smid is measured in a child process and killed before baselines launch, so the comparison engines now retain their production memory defaults on an otherwise free GPU.
- Move `python3-venv` into the bounded common apt prelude and remove the duplicate unbounded L4 apt phase.
- Add generated-script `bash -n` validation and update campaign/cache documentation.

## Why

- A best-in-class performance claim cannot use a two-year-old comparison engine or a non-production memory throttle. PyPI records vLLM 0.25.1 as the July 2026 release: [vLLM 0.25.1](https://pypi.org/project/vllm/0.25.1/).
- Current official vLLM guidance recommends uv and driver-aware PyTorch backend selection: [vLLM GPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/). The installer itself is pinned to the current July release: [uv 0.11.31](https://pypi.org/project/uv/0.11.31/).

## Verify

- Focused process-baseline, L4 onstart contract, and generated Bash syntax tests passed.
- L4 campaign dry-run still plans exactly two on-demand H100 jobs with unchanged gates and the hard $20 session ceiling; no instance was provisioned.
- Full workspace tests passed: CLI 46/46, benchmark 22/22, ingest 34/34, runtime 101/101, component 20 passed plus 1 intentional ignore.
- Workspace clippy with `-D warnings`, formatting, and diff checks passed.
- Cloud spend and mutations: $0.00 / none.

## Next

- Rebuild and pin a deployment-portable remote binary/model pair containing the production-memory baseline behavior before any paid L4 invocation; the currently pinned schema-v9 remote binary predates this source change. Then perform read-only artifact/inventory/offer/budget preflight. Paid L4 still requires a separate campaign gate.
