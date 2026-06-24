#!/usr/bin/env bash
# Compile a HuggingFace model checkpoint into a .smid binary, with the
# cubin built by the same nvcc the vast.ai box runs.
#
# Two stages:
#   1. HOST: download the checkpoint via `huggingface-cli` into
#      .hf-cache/<model_id>/. A persistent venv at .hf-cache/venv holds
#      huggingface_hub so repeat compiles don't reinstall. This handles
#      BOTH sharded models (8B+ come as model-0000N-of-0000M.safetensors
#      + an index.json) AND gated repos (set $HF_TOKEN + accept the
#      license on the HF gate page). huggingface-cli is resume-safe, so
#      a dropped 16 GB download picks up where it left off.
#   2. CUDA CONTAINER (nvidia/cuda:12.6.0-devel-ubuntu22.04): run the
#      freshly-built smid binary's `compile`, which shells out to nvcc.
#      cubin compilation targets an arch (sm_80 for a100, sm_90 for h100)
#      and does NOT need a GPU present, so this runs locally with no
#      vast.ai spend. CUDA 12.6 supports sm_90 (H100).
#
# Why Docker + not native: the dev box has no nvcc. Why huggingface-cli
# (not raw curl): sharded + gated downloads are fiddly by hand; the
# official client handles shards, auth, and resume.
#
# Usage:
#   scripts/compile-model-docker.sh <model_id> <target_sku> <out_dir>
#   scripts/compile-model-docker.sh HuggingFaceTB/SmolLM2-135M-Instruct \
#       a100-sxm-40gb ./build
#   scripts/compile-model-docker.sh meta-llama/Llama-3.1-8B-Instruct \
#       h100-sxm-80gb ./build-llama   # gated: needs $HF_TOKEN + license
#
# Env: $HF_TOKEN (optional for public models, required for gated ones).
# Requires: ./dist/smid (from scripts/build-linux-docker.sh), docker, python3+venv.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
cd "$REPO_ROOT"

MODEL_ID="${1:?usage: $0 <model_id> <target_sku> <out_dir>}"
TARGET_SKU="${2:?usage: $0 <model_id> <target_sku> <out_dir>}"
OUT_DIR="${3:?usage: $0 <model_id> <target_sku> <out_dir>}"
OUT_DIR_ABS="$(cd "$(dirname "$OUT_DIR")" 2>/dev/null && pwd)/$(basename "$OUT_DIR")"
mkdir -p "$OUT_DIR_ABS"

IMAGE="nvidia/cuda:12.6.0-devel-ubuntu22.04"
SMID_BIN="$REPO_ROOT/dist/smid"
HF_CACHE="$REPO_ROOT/.hf-cache"
MODEL_DIR="$HF_CACHE/$(echo "$MODEL_ID" | tr '/' '_')"
VENV="$HF_CACHE/venv"

if [[ ! -x "$SMID_BIN" ]]; then
  echo "missing $SMID_BIN — run scripts/build-linux-docker.sh first" >&2
  exit 1
fi
command -v python3 >/dev/null || { echo "python3 required on host" >&2; exit 1; }

# ---- Stage 1: download checkpoint via huggingface-cli (host venv). ----
mkdir -p "$HF_CACHE" "$MODEL_DIR"
if [[ ! -x "$VENV/bin/huggingface-cli" ]]; then
  echo ">>> creating venv + installing huggingface_hub (one-time)"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q huggingface_hub
fi

# Forward HF_TOKEN to the download (gated repos). Never echo the token.
if [[ -n "${HF_TOKEN:-}" ]]; then
  echo ">>> HF_TOKEN set (length ${#HF_TOKEN}); downloading $MODEL_ID (gated-aware)"
else
  echo ">>> no HF_TOKEN; downloading $MODEL_ID (public-only; will fail on gated repos)"
fi
HF_TOKEN="${HF_TOKEN:-}" "$VENV/bin/huggingface-cli" download "$MODEL_ID" --local-dir "$MODEL_DIR"
echo ">>> checkpoint at $MODEL_DIR ($(du -sh "$MODEL_DIR" | cut -f1))"

# ---- Stage 2: nvcc compile inside the CUDA container. ----
echo ">>> compiling $MODEL_ID for $TARGET_SKU inside $IMAGE"
docker run --rm \
  -v "$SMID_BIN:/usr/local/bin/smid:ro" \
  -v "$MODEL_DIR:/work/model:ro" \
  -v "$OUT_DIR_ABS:/work/out" \
  "$IMAGE" bash -c '
    set -euo pipefail
    cp /usr/local/bin/smid /tmp/smid && chmod +x /tmp/smid
    echo ">>> nvcc:"; nvcc --version | tail -2
    /tmp/smid compile --checkpoint /work/model --target '"$TARGET_SKU"' --out /work/out
    echo ">>> result:"; ls -lh /work/out/model.smid
  '

echo ">>> built: $OUT_DIR_ABS/model.smid"
ls -lh "$OUT_DIR_ABS/model.smid"