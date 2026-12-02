#!/usr/bin/env bash
# Release build of the patched llama.cpp for the host (macOS) into build/host.
# Usage: scripts/build-host.sh          (Metal on)
#        METAL=OFF scripts/build-host.sh (CPU only, into build/host-cpu)
# Env: JOBS. Run scripts/apply-patches.sh first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA="$ROOT/third_party/llama.cpp"
METAL="${METAL:-ON}"
BUILD="$ROOT/build/host"
[ "$METAL" = "ON" ] || BUILD="$ROOT/build/host-cpu"

cmake -S "$LLAMA" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL="$METAL" -DBUILD_SHARED_LIBS=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_MOE_FLASH_DIR="$ROOT/engine/moe-flash"
cmake --build "$BUILD" -j "${JOBS:-$(sysctl -n hw.ncpu)}" --target llama-cli llama-bench llama-server llama-completion
ls -la "$BUILD/bin/llama-cli" "$BUILD/bin/llama-bench" "$BUILD/bin/llama-server" "$BUILD/bin/llama-completion"
