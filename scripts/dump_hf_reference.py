#!/usr/bin/env python3
"""Dump per-layer intermediates from a HuggingFace Llama-family model.

Produces a directory of `.bin` files plus `index.json` that a
companion Rust harness (`smid component-tests compare-hf`) can diff
against smid's engine outputs to localise per-op divergences.

Convention: hooks fire on the *output* tensor of each sub-module. We
capture the input embedding, each layer's post-attention and post-MLP
hidden state (matches smid's IR boundary nodes), the final RMSNorm
output, and the LM-head logits. All written as f32 little-endian.

Usage:
    pip install torch transformers safetensors
    python scripts/dump_hf_reference.py \\
        --model HuggingFaceTB/SmolLM2-135M-Instruct \\
        --prompt "Hello, who are you?" \\
        --out  hf-reference/
"""

import argparse
import json
import os
import struct
from pathlib import Path


def render_chatml(messages, system_default="You are a helpful AI assistant named SmolLM, trained by Hugging Face"):
    """Match the runtime's ChatML rendering closely enough for the
    encoded prompt tokens to align with the L3 probe path. Production
    code uses `tokenizers::Tokenizer::apply_chat_template`; this is the
    Python equivalent so the reference dump's positions line up with
    smid's KV cache fill."""
    out = []
    if not any(m["role"] == "system" for m in messages):
        out.append(f"<|im_start|>system\n{system_default}<|im_end|>\n")
    for m in messages:
        out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    out.append("<|im_start|>assistant\n")
    return "".join(out)


def write_f32_bin(path: Path, tensor) -> None:
    import torch

    flat = tensor.detach().to(dtype=torch.float32).flatten().cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        # Plain f32 little-endian — same format the Rust side reads
        # via `from_le_bytes`. Avoid numpy.save (header bytes get in
        # the way).
        f.write(flat.tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--prompt", default="Hello, who are you?")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--use-chat-template",
        action="store_true",
        default=True,
        help="Apply ChatML wrap (default on, matches the L3 probe).",
    )
    args = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f">>> loading {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()

    if args.use_chat_template:
        text = render_chatml([{"role": "user", "content": args.prompt}])
    else:
        text = args.prompt
    print(f">>> prompt text ({len(text)} chars):\n{text}")
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"][0]
    print(f">>> {len(ids)} prompt tokens")

    captures: dict[str, "torch.Tensor"] = {}

    def hook(name):
        def fn(_module, _inputs, output):
            t = output[0] if isinstance(output, tuple) else output
            captures[name] = t
        return fn

    hooks = []
    # Embedding
    hooks.append(model.model.embed_tokens.register_forward_hook(hook("embed")))
    # Per-layer boundaries
    for i, layer in enumerate(model.model.layers):
        hooks.append(
            layer.self_attn.register_forward_hook(hook(f"layer_{i}_attn"))
        )
        hooks.append(layer.mlp.register_forward_hook(hook(f"layer_{i}_mlp")))
        hooks.append(
            layer.register_forward_hook(hook(f"layer_{i}_block"))
        )
    # Final norm + LM head
    hooks.append(model.model.norm.register_forward_hook(hook("final_norm")))
    hooks.append(model.lm_head.register_forward_hook(hook("logits")))

    print(">>> running forward pass")
    with torch.no_grad():
        model(input_ids=ids.unsqueeze(0))

    for h in hooks:
        h.remove()

    index = {
        "model": args.model,
        "prompt_text": text,
        "prompt_token_ids": ids.tolist(),
        "captures": {},
    }
    for name, t in captures.items():
        rel = f"{name}.bin"
        write_f32_bin(out_dir / rel, t)
        index["captures"][name] = {
            "path": rel,
            "shape": list(t.shape),
            "dtype": "f32",
        }
        print(f"    {name:32s} shape={list(t.shape)} → {rel}")

    with open(out_dir / "index.json", "w") as f:
        json.dump(index, f, indent=2)
    print(f">>> wrote {len(captures)} captures + index.json to {out_dir}")


if __name__ == "__main__":
    main()
