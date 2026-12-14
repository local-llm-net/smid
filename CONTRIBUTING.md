# Contributing

Smid is positioned as **opinionated research libraries**, not a commercial
serving product. Read [docs/ECOSYSTEM.md](docs/ECOSYSTEM.md) and
[docs/GOALS.md](docs/GOALS.md) before changing code.

Prefer work that:

- sharpens a defended opinion, or
- clarifies a library boundary others can depend on, or
- improves measurement honesty

over new product surface, provider sprawl, or unmeasured speed claims.

## Libraries (default)

```bash
cargo check
cargo test
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
```

## Lab packages (optional)

```bash
cargo check -p smid-lab -p smid-storage -p smid-orchestrate -p vastai-client -p xtask
cargo test -p smid-storage -p smid-orchestrate
cargo clippy --workspace --all-targets -- -D warnings
```

Paid provider work requires `--confirm-spend` and follows
[ops/GPU-OPERATIONS.md](ops/GPU-OPERATIONS.md).

## Review bar

These need explicit review:

- `.smid` archive schema or capability manifests
- exact / approximation semantics
- evaluation protocol changes
- moving lab / provider code into default members (requires an ADR)

New approximate algorithms require a declared quality budget. Do not claim
Smid is faster than a baseline without retained paired evidence
([EVALUATION](docs/EVALUATION.md)).

## Security

Please don't report security vulnerabilities in a public issue. Use this repository's **Security** tab and choose **Report a vulnerability** to send a private report. [SECURITY.md](SECURITY.md) lists what to include.
