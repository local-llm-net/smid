# Smid Documentation

This is the design and roadmap for **Smid**, a Rust AOT inference compiler. There is no code yet; what you're reading describes what we're about to build and why.

## Recommended reading order

For someone new to the project:

1. [00-vision.md](00-vision.md) — the thesis and why we think there's a 3–5× cost gap to close.
2. [01-architecture.md](01-architecture.md) — the 5-stage pipeline in one page.
3. [roadmap/README.md](roadmap/README.md) — phase × swimlane layout, plus the Mermaid gantt.
4. [targets/hardware-matrix.md](targets/hardware-matrix.md) — what we target, ranked by commercial gain.

For someone joining a specific lane (see [roadmap/README.md](roadmap/README.md) for charters):

- **Lane A — Frontend & IR:** [02-ir.md](02-ir.md), [03-ingestion.md](03-ingestion.md), [09-storage.md](09-storage.md), [11-calibration.md](11-calibration.md)
- **Lane B — Algorithms & Analysis:** [04-analysis.md](04-analysis.md), [05-algorithm-library.md](05-algorithm-library.md), [06-selection.md](06-selection.md), [10-lora.md](10-lora.md)
- **Lane C — Codegen & Backends:** [07-compilation.md](07-compilation.md), [targets/](targets/)
- **Lane D — Runtime, Infra & Tooling:** [08-runtime.md](08-runtime.md), [development/](development/), [12-evaluation.md](12-evaluation.md), [13-benchmarks.md](13-benchmarks.md)

## Tree

| Doc | Topic |
|---|---|
| [00-vision.md](00-vision.md) | Thesis, why-now, what we are not doing |
| [01-architecture.md](01-architecture.md) | 5-stage pipeline; offline/runtime split |
| [02-ir.md](02-ir.md) | Smid IR specification |
| [03-ingestion.md](03-ingestion.md) | Checkpoint formats, model configs |
| [04-analysis.md](04-analysis.md) | Weight-structure + sensitivity analysis |
| [05-algorithm-library.md](05-algorithm-library.md) | Algorithm trait + v1 catalog |
| [06-selection.md](06-selection.md) | Constrained optimization |
| [07-compilation.md](07-compilation.md) | Scheduling, fusion, codegen |
| [08-runtime.md](08-runtime.md) | OpenAI-compatible server |
| [09-storage.md](09-storage.md) | rkyv + sled cache architecture |
| [10-lora.md](10-lora.md) | LoRA strategy (3 modes) |
| [11-calibration.md](11-calibration.md) | Calibration set construction |
| [12-evaluation.md](12-evaluation.md) | Quality eval methodology |
| [13-benchmarks.md](13-benchmarks.md) | Performance baselines (vLLM, SGLang, TRT-LLM, llama.cpp) |
| [targets/](targets/) | Per-target specs + ranked hardware matrix |
| [development/](development/) | Dev workflow, vast.ai, CPU dev, CI, cost model |
| [roadmap/](roadmap/) | Phase × swimlane breakdown |
| [adr/](adr/) | Architecture Decision Records (MADR format) |
| [risks.md](risks.md) | Known risks and mitigations |
| [naming.md](naming.md) | Where the name "Smid" comes from |
| [glossary.md](glossary.md) | Terms |

## Conventions

- Each doc is < 300 lines; if a topic gets bigger it splits.
- ADRs are MADR format (Context / Decision / Consequences / Alternatives).
- ASCII tables for content that needs to grep cleanly; Mermaid for headline visual diagrams (architecture, gantt).
- Code examples are illustrative until Phase 0 lands real Rust.
