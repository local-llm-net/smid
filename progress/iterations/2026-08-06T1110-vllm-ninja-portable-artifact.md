# vllm-ninja-portable-artifact
kind: iteration   agent: root   ts: 2026-08-06T11:10:00Z
files: [campaigns/l4-bench-qwen7b-l4-policy.yaml]

## Change

Built, published, and pinned the Ninja-ready L4 worker from exact pushed
source `e19a079aa2d0a386b4106f30eb27ef04fd62941b`.

## Verify

- Targeted generated-L4-command and generated-Bash tests passed in release
  mode; release Clippy passed for all CLI targets with warnings denied.
- Binary: 32,380,440 bytes; SHA256
  `6dca0fbb85705af8d3459797c5e499a7ad210abb83a5c24f3c5e8f94185d14bb`;
  ELF BuildID `fb8eb44346ed20243aade123e9a858b2e9b129ee`; maximum required glibc
  `2.30`.
- Uploaded key:
  `artifacts/smid-binary/50/50749fb19a18556383d602120e21badd11bbc15138921736e4f9d91e77a9b51d`.

## Next

Rerun the single paired L4 cell and retain structured measurements. vLLM has
already proven model load and CUDA graph capture on this exact lane, so Ninja
completes the observed native optimized-startup dependency chain.
