# l4-protocol-portable-artifact
kind: iteration   agent: root   ts: 2026-08-05T15:50:00Z
files: [campaigns/l4-bench-qwen7b-l4-policy.yaml]

## Change

Built the exact pushed L4 benchmark-protocol fix from source
`7c0181f634dc8a9ca2a3a540d20ea01712139eb2` in the digest-pinned Bullseye
builder, published it as an immutable Smid binary, and repinned the Qwen2.5-7B
L4 benchmark. This keeps the local orchestrator and remote benchmark worker on
the same exact-SKU protocol implementation.

## Verify

- Binary: 32,377,400 bytes; SHA256
  `c7e9205f8f7cdc6d7d497ff11d566f1a5f26c4725816ac8aa4231e2975ce5d79`;
  ELF BuildID `5a4883fa0222af7aba24657faea8ec5e2759f3e5`; maximum required glibc
  `2.30`.
- Packaged CLI advertises `l4-24gb` as an exact benchmark target.
- Uploaded key:
  `artifacts/smid-binary/d1/d1cc599042659e2107dda7646c3aca6ee847a8d4bf6b77860a77e06bf4ddc687`.
- Reclaimed 46.2 GiB of disposable local dev-profile output before the build;
  retained release caches, model inputs, and immutable remote artifacts.
- Failed stale-worker run `9dadd133-58a1-40d1-946e-7b70109ca223` stopped at
  the protocol boundary and tore down at $0.0397 without CUDA compilation or
  benchmark measurements.

## Next

Preflight and relaunch the acceptance-qualified Qwen2.5-7B L4 campaign using
the exact binary/source pair. Retain measured failures and use the structured
Smid/vLLM rows to choose the next implementation batch.
