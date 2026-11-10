# Experimental Apache-2.0 open-source launch

Date: 2026-11-10

## Intent

Retire the commercial throughput product thesis and prepare the repository for
an experimental open-source research launch.

## Changes

- Adopted Apache License 2.0; workspace crates declare `license = "Apache-2.0"`.
- Rewrote README, STRATEGY, NOW, CONTRIBUTING, and agent briefing for honest
  research status (best retained ≈0.356× vs tuned vLLM).
- Added SECURITY.md and ADR 0017.
- Published the commercial relevance survey under `docs/research/`.
- Removed the retired `smid-dispatcher` crate from the tree.

## Evidence

Local documentation and license update. No paid GPU spend.

## Next

Push/tag a public experimental release when credentials allow. Optional
attribution runs remain research-only.
