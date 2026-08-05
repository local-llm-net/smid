# Exact L4 benchmark protocol

## Failed measurement attempt

- Run `19ddc29c-e494-44d2-8599-5b88133f80bd` reached L4 instance `46873144`, Vast offer `45699407`, and stopped at `$0.0372`.
- Binary/model/policy fetches and the pinned vLLM 0.25.1 environment installation completed. The benchmark then rejected `l4-24gb` before Smid JIT, quality evaluation, or baseline launch because the CLI reproducibility-protocol allowlist covered Hopper, A100, and unpinned spot labels but not the provider's first-class L4 SKU.
- Failure capture and teardown completed; no benchmark numbers were emitted, so this run is infrastructure evidence only.

## Correction

- Added a dedicated `ReproProtocol::l4_24gb()` and CLI target mapping.
- Reports retain the exact `l4-24gb` label rather than aliasing Ada results to H100 or generic CUDA.
- Protocol and CLI regression matrices now require L4 round-trip support while continuing to reject unknown target typos.

## Next experiment

Re-run the unchanged acceptance-qualified Qwen2.5-7B campaign. The failed attempt proved the artifact, control plane, and current vLLM installation path; the next run should advance directly into Smid quality and matched baseline measurement.
