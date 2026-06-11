#!/usr/bin/env bash
# Cross-compile smid for Linux/x86_64 via cargo-zigbuild.
#
# Faster than the Docker path (~5–8 min cold, ~1 min incremental) and
# works natively on Apple Silicon. Requires:
#   brew install zig
#   cargo install --locked cargo-zigbuild
#   rustup target add x86_64-unknown-linux-gnu
#
# Output: dist/smid (ELF x86_64-linux-gnu, glibc 2.28+ compatible).
#
# If this fails on system-lib cross-compile (openssl, libssl, etc.),
# fall back to scripts/build-linux-docker.sh which builds inside a
# Linux image that has the libs natively. As of 2026-06 the workspace
# uses rustls everywhere so the zigbuild path should work cleanly.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
cd "$REPO_ROOT"

for tool in zig cargo-zigbuild; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "missing tool: $tool" >&2
    echo "install with: brew install zig && cargo install --locked cargo-zigbuild" >&2
    exit 127
  fi
done

if ! rustup target list --installed 2>/dev/null | grep -q x86_64-unknown-linux-gnu; then
  echo ">>> rustup target add x86_64-unknown-linux-gnu"
  rustup target add x86_64-unknown-linux-gnu
fi

TARGET="x86_64-unknown-linux-gnu.2.28"
echo ">>> cargo zigbuild --release --locked -p smid-cli --target $TARGET"
cargo zigbuild --release --locked -p smid-cli --target "$TARGET"

mkdir -p dist
cp "target/${TARGET%%.*}/release/smid" dist/smid
strip dist/smid 2>/dev/null || true   # no-op on macOS host; the Linux binary is already stripped at build time

echo ">>> built:"
ls -lh dist/smid
file dist/smid 2>/dev/null || true
