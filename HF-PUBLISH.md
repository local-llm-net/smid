# HF-PUBLISH — HuggingFace publishing opportunity

Flagged by ds-hf (2026-06-27). This repo has work publishable to HuggingFace.

- **Artifact type:** post
- **Target HF namespace:** skelfresearch
- **Suggested HF repo id:** skelfresearch/smid
- **Maturity:** prototype
- **Why it fits (thesis tie-in):** inference-economics — a Rust AOT inference compiler that specializes a frozen checkpoint to fixed shapes/weights/hardware (per-tile algorithmic substitution, megakernel fusion) to chase the 3-5x cost-per-token gap vs TensorRT-LLM/vLLM. Flagship inference-economics thesis. (README says "no code yet" but ~107 Rust files / 17 crates exist.)
- **What to do to ship it:** 1) Write an HF blog post on the AOT-specialization thesis + the matched-quality baseline discipline (cite SKU/workload/threshold). 2) Once smid-bench runs, publish a benchmark dataset of $/M-token vs pinned baselines. 3) Update the repo's "no code yet" framing to reflect actual progress.
- **Breadth/Collection tag:** inference-economics

See ../ds-hf/workspace/sarkardipankar/ for strategy.
