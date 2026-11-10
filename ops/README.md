# Smid lab (optional)

Provider automation and paid campaigns live here so they do not define the
ecosystem API. The reusable opinions are the root `crates/`
([docs/ECOSYSTEM.md](../docs/ECOSYSTEM.md)).

Ops packages are still members of the **root** Cargo workspace, but they are
not `default-members`.

```bash
cargo check                 # research libraries only
cargo test

cargo check -p smid-lab     # optional lab CLI
cargo run -p smid-lab -- --help
cargo run -p xtask -- doctor
```

Run lab commands from `ops/` (or pass absolute campaign paths) so
`campaigns/…` resolves.

| Path | Role |
|---|---|
| `crates/smid-lab` | Full compile/serve/orchestrate CLI |
| `crates/smid-storage` | S3-compatible artifacts/telemetry |
| `crates/smid-orchestrate` | Campaign ceilings and job lifecycle |
| `crates/vastai-client` | Typed Vast client |
| `xtask` | Doctor / HF / storage / Vast / launch |
| `campaigns/` | Reproduction plans |
| `GPU-OPERATIONS.md` | Spend and credential workflow |
