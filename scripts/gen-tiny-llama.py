#!/usr/bin/env python3
"""Generate a tiny synthetic Llama-shaped checkpoint for smid ingest tests.

Produces a directory containing:
  - config.json (HuggingFace Llama config)
  - model.safetensors (matching weight tensors)

The shapes are intentionally small so the full ingest → analyze → compile
→ serve loop runs in seconds. Weights are deterministic (seeded normal).
"""

import argparse
import json
import os

import numpy as np
from safetensors.numpy import save_file


def write_byte_level_tokenizer(out_dir: str, vocab_size: int) -> None:
    """Write a minimal ByteLevel BPE tokenizer.json. Maps every byte to a
    unique token; no merges. Fine for plumbing tests — encode/decode
    round-trips arbitrary UTF-8."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPre
    from tokenizers.decoders import ByteLevel as ByteLevelDec

    alphabet = sorted(ByteLevelPre.alphabet())
    assert vocab_size >= len(alphabet), (
        f"vocab_size {vocab_size} < ByteLevel alphabet size {len(alphabet)}; "
        "bump config.vocab_size."
    )
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevelPre(add_prefix_space=False, use_regex=False)
    tok.decoder = ByteLevelDec()
    tok.save(os.path.join(out_dir, "tokenizer.json"))


ARCH_PRESETS = {
    "llama": {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "mlp_style": "gated",
        "num_kv_heads": 4,  # MHA
    },
    "mistral": {
        "architectures": ["MistralForCausalLM"],
        "model_type": "mistral",
        "mlp_style": "gated",
        "num_kv_heads": 1,  # GQA
        "extra": {"sliding_window": 32},
    },
    "qwen2": {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "mlp_style": "gated",
        "num_kv_heads": 2,  # GQA
    },
    "phi3": {
        "architectures": ["Phi3ForCausalLM"],
        "model_type": "phi3",
        "mlp_style": "fc1_fc2",
        "num_kv_heads": 4,
    },
    "gemma": {
        "architectures": ["GemmaForCausalLM"],
        "model_type": "gemma",
        "mlp_style": "gated",
        "num_kv_heads": 1,  # GQA
    },
}


def synth(out_dir: str, seed: int = 0, arch: str = "llama") -> None:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    preset = ARCH_PRESETS[arch]

    # Small but real-ish dims so ingest's `from_meta` shape inferences succeed.
    hidden_size = 64
    intermediate_size = 128
    num_heads = 4
    num_kv_heads = preset["num_kv_heads"]
    head_dim = hidden_size // num_heads  # 16
    num_layers = 2
    # Bumped from 128 → 256 so a ByteLevel BPE tokenizer (one token per
    # byte) fits cleanly.
    vocab_size = 256
    max_position_embeddings = 256
    rms_norm_eps = 1e-5

    config = {
        "architectures": preset["architectures"],
        "model_type": preset["model_type"],
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "num_hidden_layers": num_layers,
        "vocab_size": vocab_size,
        "max_position_embeddings": max_position_embeddings,
        "rms_norm_eps": rms_norm_eps,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
        "hidden_act": "silu" if preset["mlp_style"] == "gated" else "gelu",
    }
    config.update(preset.get("extra", {}))

    def rand(*shape, scale=0.02):
        # f32 normal; HF safetensors expects little-endian by default.
        return (rng.standard_normal(shape).astype(np.float32) * scale)

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rand(vocab_size, hidden_size),
        "lm_head.weight": rand(vocab_size, hidden_size),
        "model.norm.weight": np.ones((hidden_size,), dtype=np.float32),
    }
    for layer in range(num_layers):
        prefix = f"model.layers.{layer}"
        tensors[f"{prefix}.input_layernorm.weight"] = np.ones((hidden_size,), dtype=np.float32)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = np.ones((hidden_size,), dtype=np.float32)
        tensors[f"{prefix}.self_attn.q_proj.weight"] = rand(num_heads * head_dim, hidden_size)
        tensors[f"{prefix}.self_attn.k_proj.weight"] = rand(num_kv_heads * head_dim, hidden_size)
        tensors[f"{prefix}.self_attn.v_proj.weight"] = rand(num_kv_heads * head_dim, hidden_size)
        tensors[f"{prefix}.self_attn.o_proj.weight"] = rand(hidden_size, num_heads * head_dim)
        if preset["mlp_style"] == "gated":
            tensors[f"{prefix}.mlp.gate_proj.weight"] = rand(intermediate_size, hidden_size)
            tensors[f"{prefix}.mlp.up_proj.weight"] = rand(intermediate_size, hidden_size)
            tensors[f"{prefix}.mlp.down_proj.weight"] = rand(hidden_size, intermediate_size)
        else:  # fc1 / fc2 (Phi)
            tensors[f"{prefix}.mlp.fc1.weight"] = rand(intermediate_size, hidden_size)
            tensors[f"{prefix}.mlp.fc2.weight"] = rand(hidden_size, intermediate_size)

    save_file(tensors, os.path.join(out_dir, "model.safetensors"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    write_byte_level_tokenizer(out_dir, vocab_size)

    total_bytes = sum(t.nbytes for t in tensors.values())
    print(f"wrote {len(tensors)} tensors, {total_bytes:,} bytes")
    print(f"  config: {out_dir}/config.json")
    print(f"  weights: {out_dir}/model.safetensors")
    print(f"  tokenizer: {out_dir}/tokenizer.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="output checkpoint dir")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--arch",
        default="llama",
        choices=sorted(ARCH_PRESETS.keys()),
        help="model family to emulate (config.json model_type)",
    )
    args = p.parse_args()
    synth(args.out, seed=args.seed, arch=args.arch)
