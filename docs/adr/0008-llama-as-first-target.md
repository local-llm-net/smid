# ADR 0008 — Llama-3 as first model target

- Status: Accepted
- Date: planning phase

## Context

Phase 0 has to bring the whole pipeline up on *some* model. Candidates:

- Llama 3 8B / 70B (decoder-only, GQA, RMSNorm, SwiGLU MLP, RoPE)
- Mistral 7B (similar architecture)
- Qwen 2 / 2.5 (similar)
- Phi 3 (similar)
- DeepSeek V2 / V3 (MoE; out of scope for Phase 0)

## Decision

**Llama 3 8B for the smoke test; Llama 3 70B for "this is real."** in Phase 0. Mistral 7B + Qwen 2.5 land in Phase 1 (small architectural lift on top of Llama). Phi 3 + Gemma 2 + DeepSeek (dense path only) land in Phase 2. MoE / SSM are post-v1.

## Consequences

### Positive

- **Largest deployed installed base** of any open-weight LLM. Customer demand for Llama-3 inference optimisation is real and immediate.
- **Mature tokenizer + checkpoint format** (safetensors). HuggingFace's `tokenizers` and `safetensors` Rust crates work cleanly.
- **Well-understood architecture.** GQA, RoPE, RMSNorm, SwiGLU MLP. Reference implementations everywhere.
- **8B fits a single A100 40 GB** — ideal for Phase 0 dev iteration on cheap test hardware.
- **70B fits on one H100 SXM 80 GB** at FP16 — the "this is real" target. Forces megakernel fusion + tile-shape autotuning.

### Negative

- **Llama 3 license has restrictions.** Permissive but not unlimited (e.g., the named-product clause). We verify with legal before any external distribution; v0.5 customer onboarding requires customer-provided weights anyway.
- **Mistral / Qwen architectural differences are small but real.** Mistral has sliding-window attention by default; Qwen has its own RoPE settings. We add support in Phase 1.
- **DeepSeek V3 is MoE.** Out of scope for v1; revisit post-GA.

## Phase 0 checkpoint

`meta-llama/Meta-Llama-3-8B-Instruct` and `meta-llama/Meta-Llama-3-70B-Instruct`. (Instruct, not Base, because chat-style workloads dominate inference $-spend.)

## Phase 1 expansion

- Mistral 7B Instruct (sliding-window attention by default; per-head algorithm selection handles it).
- Qwen 2.5 7B / 14B / 72B Instruct (different RoPE settings than Llama).

## Phase 2 expansion

- Phi 3 / 3.5 Instruct.
- Gemma 2.
- DeepSeek V2 / V3 (dense path; MoE deferred to v1.1+).

## Alternatives considered

### Mistral first

Reasonable; sliding-window attention is interesting for the algorithm-library-per-head story. Rejected because Llama-3 has bigger commercial pull.

### A custom small "smoke" model

Fastest dev iteration. Rejected because it doesn't validate against any production stack; benchmark fairness against vLLM / SGLang / TRT-LLM requires a known model they support.

### MoE first (DeepSeek V3)

The MoE space is interesting but Phase 0 already has full plates. Pulling MoE forward adds new IR patterns and a new selection problem; it's the wrong place to start.

## See also

- [../03-ingestion.md](../03-ingestion.md).
- [../roadmap/phase-0-foundation.md](../roadmap/phase-0-foundation.md).
- [../roadmap/phase-1-exact-spec.md](../roadmap/phase-1-exact-spec.md).
