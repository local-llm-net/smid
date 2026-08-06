# vllm-readiness-portable-artifact
kind: iteration   agent: root   ts: 2026-08-06T00:35:00Z
files: [campaigns/l4-bench-qwen7b-l4-policy.yaml]

## Change

Built and published exact pushed source
`14c7642b50a6e72c341d726c06cb428fda14dc36`, containing current-vLLM Python
header provisioning and fail-fast process liveness, then repinned the Qwen7B
L4 acceptance campaign.

## Verify

- Smid Bench: 23/23 release tests passed.
- Smid CLI: 79/79 release tests and 2/2 release integration tests passed.
- Release Clippy passed across both crates and all targets with warnings
  denied; format and diff checks passed.
- Binary: 32,380,440 bytes; SHA256
  `1dd198222715724489c607ac18e2fe3d0efc68b0e65423c7a1a6b63efd23c0fc`;
  ELF BuildID `512d96172ed399d4c1fff84c35449f60e8732f7d`; maximum required glibc
  `2.30`.
- Uploaded key:
  `artifacts/smid-binary/11/11a0df2879a01bb6fe054bcc2ce752c3fb8868ac3c57e6b4b678322ee996ff13`.
- Local filesystem has 223 GiB free; no retained model inputs or immutable
  remote artifacts were removed.

## Next

Preflight and rerun the single paired Qwen2.5-7B L4 measurement. Once paired
rows land, stop changing harness controls and pivot the next batch to the
dominant measured Smid performance bottleneck.
