# How to help test smid

You don't need to write code to help smid. Running it on your own machine and telling us what happened is one of the most useful contributions there is: it shows where smid works, where it breaks, and how fast it is on hardware we don't have.

## What to run

Install smid with a clone of the repository; rustup installs the toolchain pinned in [rust-toolchain.toml](../rust-toolchain.toml). Then:

1. `cargo test --lib` and note the pass / fail / ignored counts per crate
2. Optional: `cargo check -p smid-lab` and `cargo run -p smid-lab -- --help`

Write down the tokens/s, peak memory and load time if they're shown, plus every step that didn't work as documented.

## How to report

- **Open a [Test report](https://github.com/local-llm-net/smid/issues/new?template=test-report.yml)** issue. The form asks for OS, CPU, GPU, RAM, version, model, command, tokens/s, result and logs, and labels it `test-report`.
- Or comment on the **[community test matrix](https://github.com/local-llm-net/smid/issues/22)** with the same details; it tracks which platforms have been tested.
- If something is clearly a bug (a crash, wrong output, an error message), a bug report with the logs is even better.

Reports that say "it works" are as valuable as failures.

## What we're especially looking for

- Operating systems and CPU architectures that CI doesn't cover (Windows, macOS, ARM64)
- GPU runs (CUDA, Metal, Vulkan, ROCm) next to a CPU-only run on the same machine
- Low-memory machines (8 GB RAM or less)
- Install friction on a clean machine

Issues labelled [`testing`](https://github.com/local-llm-net/smid/labels/testing) list specific things to try, and some of them are about writing tests if you'd rather code.
