# Rust API

The smid crates are not published on crates.io yet, so there is no docs.rs
page ([#11](https://github.com/skelf-labs/smid/issues/11)). Build the API
documentation for the default-member crates locally:

```bash
git clone https://github.com/skelf-labs/smid.git && cd smid
cargo doc --no-deps --open   # rustup installs the pinned toolchain on first run
```

To depend on a crate, use a git dependency, for example:

```toml
[dependencies]
smid-ir = { git = "https://github.com/skelf-labs/smid" }
```

The `.smid` schema and the crate APIs may still change.

| Crate | Role |
|---|---|
| `smid-ir` | Typed IR and immutable `.smid` archive schema |
| `smid-ingest` | Safetensors → normalized IR |
| `smid-cache` | Content-addressed cache (sled index + `BlobStore` trait) |
| `smid-analysis` / `smid-algorithms` / `smid-selection` | Evidence and exact-only selection |
| `smid-codegen-cuda` / `smid-codegen-cpu` | Target payloads |
| `smid-runtime` | Load, schedule, OpenAI-compatible serve |
| `smid-eval` | Quality checks, component tags, replayable mismatch evidence |
| `smid-bench` | Paired throughput / quality harness pieces |
| `smid-component-tests` | Layer verifiers against a CPU reference |

The optional lab under `ops/` (the `smid-lab` CLI and its provider clients) is
excluded from `default-members`; document it with
`cargo doc -p smid-lab --no-deps --open`. See [Architecture](ARCHITECTURE.md)
for how the crates fit together.
