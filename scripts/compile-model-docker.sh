#!/usr/bin/env bash
# Compile a HuggingFace model checkpoint into a .smid binary, with the
# cubin built by the same nvcc the vast.ai box runs.
#
# Two stages, no Python anywhere:
#   1. HOST: curl the checkpoint files from HF into .hf-cache/<model_id>/.
#      (SmolLM2-135M-Instruct is a public model; no token needed.)
#   2. CUDA CONTAINER (nvidia/cuda:12.6.0-devel-ubuntu22.04): run the
#      freshly-built smid binary's `compile`, which shells out to nvcc.
#      cubin compilation targets an arch (sm_80 for a100) and does NOT
#      need a GPU present, so this runs locally with no vast.ai spend.
#
# Why Docker + not native: the dev box has no nvcc. Why not pip: the
# cuda:devel image ships no pip, and bootstrapping pip (PEP 668) is
# fiddly; curl'ing HF resolve URLs is simpler and deterministic.
#
# Usage:
#   scripts/compile-model-docker.sh <model_id> <target_sku> <out_dir>
#   scripts/compile-model-docker.sh HuggingFaceTB/SmolLM2-135M-Instruct \
#       a100-sxm-40gb ./build
#
# Requires: ./dist/smid (from scripts/build-linux-docker.sh), docker, curl.
# Output: <out_dir>/model.smid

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

if [[ ! -x "$SMID_BIN" ]]; then
  echo "missing $SMID_BIN — run scripts/build-linux-docker.sh first" >&2
  exit 1
fi
command -v curl >/dev/null || { echo "curl required on host" >&2; exit 1; }

# ---- Stage 1: download checkpoint files on the host via HF resolve. ----
# Files smid's compile reads: config.json, weights, tokenizer files.
# tokenizer.json + tokenizer_config.json are embedded into the .smid so
# the server can format instruct prompts + decode. The BPE merges/vocab
# are fallback for tokenizers when tokenizer.json is absent (kept for
# completeness). generation_config + special_tokens_map are small.
FILES=(
  config.json
  model.safetensors
  tokenizer.json
  tokenizer_config.json
  special_tokens_map.json
  generation_config.json
  merges.txt
  vocab.json
)
BASE="https://huggingface.co/${MODEL_ID}/resolve/main"
mkdir -p "$MODEL_DIR"
for f in "${FILES[@]}"; do
  if [[ -s "$MODEL_DIR/$f" ]]; then
    echo ">>> have $f ($(wc -c < "$MODEL_DIR/$f") bytes)"
    continue
  fi
  echo ">>> curl $f"
  curl -fL --retry 3 "$BASE/$f" -o "$MODEL_DIR/$f"
done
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