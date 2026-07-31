# 03 — Ingestion

Ingestion turns a frozen checkpoint into Smid IR plus a content-addressed weight store. It is the boundary between the upstream framework world (PyTorch, HuggingFace) and Smid's own representations. After this stage, nothing downstream looks at framework concepts.

## Inputs

- **Checkpoint**, in one of:
  - `safetensors` — primary, mandatory. Use `safetensors` crate from HuggingFace.
  - PyTorch `.pt` / `.pth` — secondary; we convert to safetensors as a preprocess step. We don't unpickle untrusted `.pt` files in-process.
  - GGUF — secondary; primarily for llama.cpp interop and benchmark fairness (we want to be able to ingest exactly the GGUF llama.cpp would ingest).
- **Tokenizer**, in HuggingFace's `tokenizers` JSON format.
- **Model config**, the upstream `config.json`.
- **Architecture hint** (optional). If the config doesn't disambiguate (e.g., a fine-tuned variant), the user can supply `--arch llama-3` or similar.

## Outputs

- **Smid IR** (`module.smid-ir`), an rkyv archive describing the dataflow graph (see [02-ir.md](02-ir.md)).
- **Content-addressed weight store** at `cas/<blake3>.bin` for each unique tensor.
- **Tokenizer artifact** copied through unchanged; we don't transform tokenizers.
- **Manifest** — an rkyv archive listing all referenced weights, their hashes, and the model config.

## Architecture coverage in v1

**Decoder-only LLMs only.** The recognised architectures map to a single canonical IR pattern (transformer block = QKV-projection + attention + output-projection + MLP-up + MLP-down + RMSNorm).

| Family | Arch hint | Executable status |
|---|---|---|
| Llama 1 / 2 / 3 | `llama` | Core dense path plus Llama 3.1/3.3 piecewise-frequency RoPE scaling execute on the Rust CPU runtime and emitted CPU/CUDA kernels; matching static Q/K schedules fold into the decode projection-to-attention megakernel, while other scaled-RoPE variants fail closed |
| Mistral 7B | `mistral` | Dense path implemented; configured sliding-window attention is enforced by CPU execution and emitted CUDA |
| Qwen 2 / 2.5 | `qwen` | Dense full-attention path including Q/K/V projection biases implemented in IR, CPU execution, emitted CUDA, and binary packaging. Disabled legacy sliding-window hints normalize to full attention; enabled/per-layer sliding policies fail closed; checkpoint/silicon validation remains |
| Qwen 3 dense | `qwen3` | Dense gated-MLP path with mandatory per-head Q/K RMSNorm before RoPE implemented in IR and shared CPU/CUDA execution. Single-token BF16 Q/K/V projection, both head norms, standard RoPE, KV append, and GQA fold into one generated decode kernel; unsupported head geometry retains the split fallback. Sliding-attention, projection-bias, non-default `rope_parameters`, and MoE variants fail closed; real-checkpoint/silicon validation remains |
| Phi 3 / 3.5 / 4 text | `phi3` | Fused QKV and gate/up checkpoint layouts execute across the family; Phi-3 LongRoPE short/long per-pair schedules and attention scaling execute on the Rust CPU runtime and emitted CPU/CUDA kernels. Canonical Phi-4 text uses the same verified layout with standard RoPE at theta 250,000; real-checkpoint and silicon validation remains |
| Gemma 1 | `gemma` | Canonical two-norm pre-norm blocks, explicit GQA head dimensions, default RoPE parameters, GELU-tanh gated MLPs, scaled embeddings, tied LM head, and `1 + gamma` RMSNorm lower exactly; bidirectional, scaled-RoPE, and non-full layer policies fail closed; real-checkpoint/silicon validation remains |
| Gemma 2 | `gemma2` | Executable lowering implements explicit head dimensions, alternating sliding/full attention, checkpoint-defined score scaling and softcaps, GELU-tanh MLPs, scaled embeddings, four-norm residual blocks, `1 + gamma` RMSNorm, and final-logit softcapping; checkpoint/silicon validation remains |
| Gemma 3 text | `gemma3_text` | Text-only lowering adds per-head Q/K RMSNorm, BF16-rounded embedding scaling, five-local/one-global attention cadence, distinct local/global RoPE bases, and default/linear full-attention RoPE. Eligible single-token Q/K-normalized local and factor-scaled global layers fold through KV append and GQA into the decode megakernel; unsupported head geometry retains the split fallback. Top-level multimodal `gemma3` remains fail-closed; real-checkpoint/silicon validation remains |
| DeepSeek V2 / V3 | `deepseek` | Partial: dense Llama-shaped layers only; MLA and MoE remain |
| Mixtral | — | Not supported yet; MoE routing is required |

Out of scope for v1:

- Encoder-decoder (T5 family) — v1.1+
- MoE architectures — v1.1+
- State-space models (Mamba family) — v1.1+
- Multimodal (vision tower + LLM) — post-GA
- Diffusion transformers — out of scope

The scope decision is principled: every additional family is one or more new IR patterns and recalibrates the algorithm library. We pick the intersection that's largest by deployed inference dollar — decoder-only LLMs of the Llama-family shape — and ship.

## The pipeline

```
checkpoint            tokenizer           config.json
    ↓                     ↓                     ↓
[ 1. Inspect ] ←------- [ 2. Resolve arch ]
    ↓
[ 3. Hash + dedupe weights to CAS ]
    ↓
[ 4. Build IR from config ] ←--- arch hint, if needed
    ↓
[ 5. Validate IR vs. checkpoint ]   (every weight ref resolves; shapes match)
    ↓
[ 6. Write rkyv archive + manifest ]
```

### 3. Hash + dedupe

Every tensor in the safetensors file is hashed (`blake3`) and written to `cas/<hash>.bin` if not already present. Cross-checkpoint reuse of identical tensors (e.g., embeddings shared across a base + instruct fine-tune) gets natural dedup. The IR's weight refs use the hashes.

### 4. Build IR

The architecture-specific module reads the config (e.g., `LlamaConfig` for `llama`) and emits the IR pattern:

```text
input_ids → embed(token_table, ids) →
loop over N transformer blocks:
    norm → qkv_proj → attention(K-cache, V-cache) → o_proj → +residual
    norm → mlp_up → silu → mlp_gate → mlp_down → +residual
final norm → lm_head_proj → sample
```

Each box is one or more IR ops; the algorithm library will pattern-match against ranges of ops to select implementations later.

### 5. Validation

Before writing the archive: every weight ref the IR mentions must exist in the checkpoint, every config field the IR depends on must be set, and features the current lowering would discard must be absent. Unknown explicit `model_type` values, missing operands, unsupported biases or RoPE scaling modes, partial/interleaved rotary layouts, incompatible activations, invalid numeric configuration, and MoE expert tensors fail closed with the exact model type or tensor name. Qwen 2 Q/K/V biases are explicit broadcast ops and their vector sizes are validated; raw Qwen 2.5 configs that retain a numeric `sliding_window` while setting `use_sliding_window: false` normalize to full attention, while enabled or per-layer sliding policies are rejected. Dense Qwen 3 requires head-sized `q_norm`/`k_norm` operands and inserts them between the corresponding projections and RoPE; unsupported sliding-attention, projection-bias, custom `rope_parameters`, and MoE configurations are rejected. Llama 3.1/3.3 piecewise RoPE, Phi-3 LongRoPE, and Gemma 3 linear full-attention RoPE are explicit IR scaling modes. Gemma 1 preserves its canonical two-norm block and accepts only default RoPE, while Gemma 2/3 validate non-standard projection dimensions, four norm operands, activation, and their canonical layer policies; Gemma 3 additionally validates per-layer RoPE maps and rejects multimodal top-level checkpoints. This prevents an apparently valid Llama-shaped binary from being produced for a different architecture.

## What the user sees

```
$ smid ingest \
    --checkpoint  ./meta-llama-3-8b-instruct/ \
    --arch        llama-3 \
    --out         ./smid-cache/llama-3-8b/
[1/6] Inspecting checkpoint... 32 layers, hidden=4096, kv_heads=8, vocab=128256
[2/6] Architecture resolved: llama (decoder-only)
[3/6] Hashed 291 tensors → CAS (12.7 GB, 0 dedup hits — fresh import)
[4/6] Built IR: 11,328 ops, 96 weight refs
[5/6] Validation: ok (shapes, refs, tokenizer all consistent)
[6/6] Wrote ./smid-cache/llama-3-8b/module.smid-ir (3.1 MB)
       Manifest: ./smid-cache/llama-3-8b/manifest.smid
```

The CAS directory is the durable artifact. The `module.smid-ir` is small (no weights, just shape and structure); pulling it onto a remote box for inspection is cheap.

## Reproducibility guarantee

Same checkpoint bytes → same `module.smid-ir` bytes → same content-addressed hash. We test this in CI: ingest twice, compare archive bytes, fail on diff.

## Edge cases worth calling out

- **Tied embeddings.** Many models share `token_table` and `lm_head_proj.weight`. The IR represents this as two weight refs to the same hash; the algorithm library's analysis runs once.
- **Sliding-window attention.** Mistral's configured window is stored on every attention op; Gemma 2 alternates local and full attention, while Gemma 3 defaults to five local layers followed by one full layer. CPU execution and generated CUDA enforce all policies. The KV cache currently retains full history, while attention compute and reads are bounded to the visible window.
- **GQA / MQA.** Reflected as different head counts on Q vs. KV; the IR's QKV projection ops carry separate output dims.
- **RoPE precomputation.** Sin/cos tables are computed at ingest time and stored as weight refs (precomputed, not at runtime).
- **Custom fine-tunes.** If `config.json` has no known `model_type`, ingestion fails instead of guessing Llama. Only metadata-only legacy checkpoints retain the canonical Llama-layout fallback.

## Future hooks

The architecture matching layer is the natural extension point for MoE / SSM. Schema changes are explicit: readers reject an older archive with an actionable version mismatch, and the checkpoint must be recompiled.
