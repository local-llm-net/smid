#!/usr/bin/env bash
# Compile a HuggingFace model checkpoint into a .smid binary, with the
# cubin built by the same nvcc the vast.ai box runs.
#
# Two stages, both containerized (no host python/pip needed — the dev
# box's python3 has no ensurepip, and the cuda image has no pip):
#   1. python:3.12-slim — `hf download` (the huggingface_hub CLI;
#      `huggingface-cli` is deprecated) into .hf-cache/<model_id>/.
#      Handles sharded models (8B+ come as
#      model-0000N-of-0000M.safetensors + index.json) AND gated repos
#      (set $HF_TOKEN + accept the license on the HF gate page). The
#      download is resume-safe, so a dropped 15 GB transfer picks up
#      where it left off.
#   2. nvidia/cuda:12.6.0-devel-ubuntu22.04 — `smid compile`, which
#      shells out to nvcc. cubin targets an arch (sm_80 a100, sm_90 h100)
#      and does NOT need a GPU present, so this runs locally with no
#      vast.ai spend. CUDA 12.6 supports sm_90 (H100).
#
# Usage:
#   scripts/compile-model-docker.sh <model_id> <target_sku> <out_dir>
#   scripts/compile-model-docker.sh Qwen/Qwen2.5-7B-Instruct \
#       h100-sxm-80gb ./build-qwen          # open, no token
#   scripts/compile-model-docker.sh meta-llama/Llama-3.1-8B-Instruct \
#       h100-sxm-80gb ./build-llama         # gated: needs $HF_TOKEN
#
# Env: $HF_TOKEN (optional for public models, required for gated ones).
# Requires: ./dist/smid (from scripts/build-linux-docker.sh), docker.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
cd "$REPO_ROOT"

MODEL_ID="${1:?usage: $0 <model_id> <target_sku> <out_dir>}"
TARGET_SKU="${2:?usage: $0 <model_id> <target_sku> <out_dir>}"
OUT_DIR="${3:?usage: $0 <model_id> <target_sku> <out_dir>}"
OUT_DIR_ABS="$(cd "$(dirname "$OUT_DIR")" 2>/dev/null && pwd)/$(basename "$OUT_DIR")"
mkdir -p "$OUT_DIR_ABS"

CUDA_IMAGE="nvidia/cuda:12.6.0-devel-ubuntu22.04"
PY_IMAGE="python:3.12-slim"
SMID_BIN="$REPO_ROOT/dist/smid"
HF_CACHE="$REPO_ROOT/.hf-cache"
MODEL_DIR="$HF_CACHE/$(echo "$MODEL_ID" | tr '/' '_')"
PIP_CACHE="$HF_CACHE/pip-cache"
mkdir -p "$MODEL_DIR" "$PIP_CACHE"

if [[ ! -x "$SMID_BIN" ]]; then
  echo "missing $SMID_BIN — run scripts/build-linux-docker.sh first" >&2
  exit 1
fi

# ---- Stage 1: download checkpoint via huggingface-cli in a python container. ----
# Forward HF_TOKEN to the download (gated repos). Never echo the token.
if [[ -n "${HF_TOKEN:-}" ]]; then
  echo ">>> HF_TOKEN set (length ${#HF_TOKEN}); downloading $MODEL_ID (gated-aware)"
  TOKEN_ENV=(-e "HF_TOKEN=$HF_TOKEN")
else
  echo ">>> no HF_TOKEN; downloading $MODEL_ID (public-only; will fail on gated repos)"
  TOKEN_ENV=()
fi
docker run --rm \
  -v "$MODEL_DIR:/work/model" \
  -v "$PIP_CACHE:/root/.cache/pip" \
  "${TOKEN_ENV[@]}" \
  "$PY_IMAGE" bash -c '
    set -euo pipefail
    pip install -q --upgrade huggingface_hub
    # huggingface-cli is deprecated and no longer functional in current
    # huggingface_hub; the package now ships `hf` as the CLI. `hf download`
    # is resume-safe and handles sharded models + gating (HF_TOKEN).
    hf download "'"${MODEL_ID}"'" --local-dir /work/model
  '
echo ">>> checkpoint at $MODEL_DIR ($(du -sh "$MODEL_DIR" | cut -f1))"

# ---- Stage 2: nvcc compile inside the CUDA container. ----
echo ">>> compiling $MODEL_ID for $TARGET_SKU inside $CUDA_IMAGE"
docker run --rm \
  -v "$SMID_BIN:/usr/local/bin/smid:ro" \
  -v "$MODEL_DIR:/work/model:ro" \
  -v "$OUT_DIR_ABS:/work/out" \
  "$CUDA_IMAGE" bash -c '
    set -euo pipefail
    cp /usr/local/bin/smid /tmp/smid && chmod +x /tmp/smid
    echo ">>> nvcc:"; nvcc --version | tail -2
    /tmp/smid compile --checkpoint /work/model --target '"$TARGET_SKU"' --out /work/out
    echo ">>> result:"; ls -lh /work/out/model.smid
  '

echo ">>> built: $OUT_DIR_ABS/model.smid"
ls -lh "$OUT_DIR_ABS/model.smid"