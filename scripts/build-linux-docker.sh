#!/usr/bin/env bash
# Cross-compile the smid Linux binary via Docker.
#
# Output: ./dist/smid (ELF x86_64-linux-gnu, stripped).
# First run is ~10–15 min with a cold Cargo cache. BuildKit persists
# registry, git, and release-target caches across source changes, so
# subsequent builds reuse both dependencies and unchanged crate outputs.
#
# Requires a Docker runtime (Docker Desktop, OrbStack, Colima, etc.)
# with buildx. The Dockerfile is a multi-stage build with a `scratch`
# export stage that holds only the binary.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v docker >/dev/null 2>&1; then
  # OrbStack ships its docker shim under xbin/ but doesn't symlink it
  # into /opt/homebrew/bin until the user grants permission in the GUI.
  # Add it to PATH transparently so scripted builds work on first run.
  ORB_XBIN="/Applications/OrbStack.app/Contents/MacOS/xbin"
  if [[ -x "$ORB_XBIN/docker" ]]; then
    export PATH="$ORB_XBIN:$PATH"
  fi
fi
if ! command -v docker >/dev/null 2>&1; then
  echo "docker not found in PATH. Install Docker Desktop, OrbStack, or Colima." >&2
  echo "  macOS: 'brew install --cask orbstack' or 'brew install colima docker'" >&2
  exit 127
fi
# OrbStack doesn't register docker-buildx as a CLI plugin on first run;
# wire it up if missing so 'docker buildx' works.
if ! docker buildx version >/dev/null 2>&1; then
  mkdir -p "$HOME/.docker/cli-plugins"
  if [[ -x "/Applications/OrbStack.app/Contents/MacOS/xbin/docker-buildx" ]]; then
    ln -sf /Applications/OrbStack.app/Contents/MacOS/xbin/docker-buildx \
      "$HOME/.docker/cli-plugins/docker-buildx"
  fi
fi

mkdir -p dist

# Force linux/amd64 because vast.ai hosts are overwhelmingly x86_64.
# OrbStack on Apple Silicon emulates this via Rosetta (~1.5× slower
# than native; much faster than qemu).
echo ">>> docker buildx build --platform linux/amd64 --target export → dist/smid"
docker buildx build \
  --platform linux/amd64 \
  --target export \
  --output "type=local,dest=$REPO_ROOT/dist" \
  -f Dockerfile.build \
  .

echo ">>> built:"
ls -lh dist/smid
file dist/smid 2>/dev/null || true
