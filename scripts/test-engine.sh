#!/usr/bin/env bash
# Build and run the engine's unit tests against the CPU-only host build (build/host-cpu).
# Run scripts/apply-patches.sh first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build/host-cpu"
[ -f "$BUILD/build.ninja" ] || METAL=OFF "$ROOT/scripts/build-host.sh"
cmake --build "$BUILD" -j "${JOBS:-$(sysctl -n hw.ncpu)}" --target test-moe-flash-remap
"$BUILD/bin/test-moe-flash-remap" "$BUILD/test-moe-flash-remap.bin"
