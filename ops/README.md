# Smid lab (optional)

This directory holds **paid reproduction machinery**: object storage, campaign
orchestration, Vast client, and the `smid-lab` CLI.

It is **not** the ecosystem API. Reusable opinions and libraries live in the
repository root ([docs/ECOSYSTEM.md](../docs/ECOSYSTEM.md)).

Packages here are Cargo workspace members but are excluded from
`default-members`, so plain `cargo check` / `cargo test` build libraries only.

## Commands

```bash
cargo check                 # research libraries only
cargo test

cargo check -p smid-lab     # this lab CLI
cargo run -p smid-lab -- --help
cargo run -p xtask -- doctor
```

Run lab commands with `ops/` as the working directory (or pass absolute
`campaigns/…` paths) so campaign YAML resolves.

## Layout

| Path | Role |
|---|---|
| `crates/smid-lab` | Compile / serve / orchestrate CLI (`smid-lab`) |
| `crates/smid-storage` | S3-compatible artifacts and telemetry |
| `crates/smid-orchestrate` | Campaign ceilings and job lifecycle |
| `crates/vastai-client` | Typed Vast API client |
| `xtask` | Doctor / HF / storage / Vast / launch helpers |
| `campaigns/` | Reproduction plans (L0–L4, attribution) |
| `GPU-OPERATIONS.md` | Spend and credential workflow |

Credentials use a private env file shaped like the repo-root `.env.example`.
Nothing auto-sources secrets. Paid runs require `--confirm-spend`.
