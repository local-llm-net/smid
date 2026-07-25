# deployment-artifact-integrity
kind: iteration   agent: codex   ts: 2026-07-25T13:25:25Z
git_sha: 24dbf50
files: [.dockerignore:15, scripts/.env.example:1, docs/development/object-storage.md:94]

## Change

Built the actual remote deployment artifact inside the pinned Debian bullseye
container rather than treating the host-native release executable as portable.
The stripped 30 MiB x86-64 ELF in `dist/smid` requires at most `GLIBC_2.30`,
reports `smid 0.1.0`, and has SHA-256
`386bea3d3a8e84681c1e4ee92187b597394fc98e90dcb454a11d596e63f2bccd`.

Added `build*/` to `.dockerignore`. The first build attempt exposed that local
checkpoint/build directories were missing from the Docker exclusions: the
context had transferred 9.36 GiB and was still growing when stopped. The
corrected context is 2.20 MiB.

Clarified credential setup: the ignored file is root `.env.local` (copied from
`scripts/.env.example`), the raw smoke script auto-loads it, and the `smid` CLI
requires its values exported into the process environment. This supersedes the
previous iteration's mistaken reference to `scripts/.env.local`.

## Why

Native binaries built against a newer host glibc have already failed on
vast.ai Ubuntu images. Uploading the locally validated executable would have
repeated that paid-run failure. Oversized Docker contexts also waste time and
could copy proprietary checkpoint caches into a local build context even
though none are needed to compile the CLI.

## Verify

- Docker build context after the fix — 2.20 MiB.
- `file dist/smid` — stripped Linux x86-64 PIE.
- Highest imported glibc symbol — `GLIBC_2.30`.
- `dist/smid component-tests smoke` — passed on the host.
- The same command inside `rust:1.85-bullseye` — passed.
- `dist/smid --version` — `smid 0.1.0`.

## Next

Once root `.env.local` or the current process environment contains the vast.ai
and object-store credentials, validate object storage and list smid-labelled
vast.ai instances read-only. Upload this exact content-addressed `dist/smid`
artifact only after those checks pass. Do not provision L4 until the operator
separately approves the one A100-80GB job and its $5/job, $40/session,
3900-second ceiling.
