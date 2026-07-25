# release-readiness
kind: iteration   agent: codex   ts: 2026-07-25T11:24:44Z
git_sha: 625cfdf
files: [README.md:1, Cargo.toml:25, crates/smid-cli/Cargo.toml:4]

## Change

Replaced the obsolete “no code yet” README with an honest, runnable project
overview: current L0–L3 evidence, the open L4 gate, gated approximation status,
quick-start commands, compiler flow, benchmark integrity rules, and operational
spend guard. Corrected all Cargo package metadata to inherit the repository's
actual `LICENSE` file instead of advertising MIT/Apache while that file says
all rights reserved.

Built and validated an optimized Linux x86-64 `smid 0.1.0` executable from the
current source. The 39 MiB ELF has SHA-256
`12161a241c556cd69a63d135929eaed7ad6417ef307f871e4a80c7829c546772`.

## Why

Public project framing and package metadata are part of reproducibility and
trust. The old README contradicted the 17-crate implementation, while the Cargo
license expression contradicted the controlling license text. The deployment
path also needed a known-good release artifact before external credentials are
introduced.

## Verify

- `cargo metadata --no-deps --format-version 1` — every workspace package
  resolves `license_file` to the root `LICENSE`, with no SPDX license claim.
- `cargo check --workspace` — passed (existing warnings only).
- `target/release/smid component-tests smoke` — passed.
- `target/release/smid --version` — `smid 0.1.0`.
- `smid orchestrate --campaign campaigns/l4-bench-diag.yaml --dry-run` — one
  A100-80GB Qwen2.5-7B L4 job; no provisioning.
- `git diff --check` — passed.

## Next

Add vast.ai and object-store credentials through the ignored
`scripts/.env.local` file or process environment. Validate storage access and
list existing smid-labelled vast.ai instances read-only, then upload the
content-addressed release binary. Before provisioning the one-job A100 L4
campaign, present its exact $5/job, $40/session, 3900-second ceiling for fresh
operator approval.
