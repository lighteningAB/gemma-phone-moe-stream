#!/usr/bin/env bash
# Build tools/moe-gpu-bench. Usage: tools/moe-gpu-bench/build.sh android|host [push]
#   android: arm64-v8a, OpenCL + CPU (armv8.6-a+dotprod+i8mm+fp16, as the opencl-a86 variants) -> build/moe-gpu-bench/android
#   host:    CPU only (smoke test of the graph and the file reading)                           -> build/moe-gpu-bench/host
#   push:    copy the android binary, libomp.so and the ids file to $DEST (default /data/local/tmp/gemma/moe-gpu-bench-patched/)
# Env: WORKAROUNDS=1 compiles --spoof and --fix-cvt (for a backend without patches 0015-0018; build dir android-workarounds).
# Same NDK and OpenCL loader as scripts/build-android.sh (run that once first: it builds third_party/opencl/install).
set -euo pipefail
WHAT="${1:?usage: $0 android|host [push]}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WA=OFF
[ "${WORKAROUNDS:-0}" = 1 ] && WA=ON
OUT="$ROOT/build/moe-gpu-bench/$WHAT"
[ "$WA" = ON ] && OUT="$OUT-workarounds"
if [ "$WHAT" = android ]; then
  SDK="${ANDROID_SDK:-$HOME/Library/Android/sdk}"
  NDK="${ANDROID_NDK:-$SDK/ndk/${NDK_VERSION:-27.1.12297006}}"
  PFX="$ROOT/third_party/opencl/install"
  [ -f "$PFX/lib/libOpenCL.so" ] || { echo "run scripts/build-android.sh opencl once first (OpenCL loader missing)" >&2; exit 1; }
  cmake -S "$HERE" -B "$OUT" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
    -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PFX/include" -DOpenCL_LIBRARY="$PFX/lib/libOpenCL.so" \
    -DGGML_CPU_ARM_ARCH="${ARM_ARCH:-armv8.6-a+dotprod+i8mm+fp16}" -DMOE_GPU_BENCH_WORKAROUNDS="$WA"
else
  cmake -S "$HERE" -B "$OUT" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF
fi
cmake --build "$OUT" -j "${JOBS:-$(sysctl -n hw.ncpu)}" --target moe-gpu-bench
ls -la "$OUT/moe-gpu-bench"
if [ "${2:-}" = push ] && [ "$WHAT" = android ]; then
  DEST="${DEST:-/data/local/tmp/gemma/moe-gpu-bench-patched}"
  ADB=(adb ${ANDROID_SERIAL:+-s "$ANDROID_SERIAL"})
  "${ADB[@]}" shell "mkdir -p $DEST"
  "${ADB[@]}" push "$OUT/moe-gpu-bench" "$DEST/moe-gpu-bench"
  # OpenMP runtime: the one the other variants already use
  "${ADB[@]}" shell "[ -f $DEST/libomp.so ] || cp /data/local/tmp/gemma/opencl-a86/libomp.so $DEST/libomp.so"
  for f in "$ROOT"/build/moe-gpu-bench/ids-*.bin; do [ -f "$f" ] && "${ADB[@]}" push "$f" "$DEST/"; done
  "${ADB[@]}" shell "chmod 755 $DEST/moe-gpu-bench; ls -la $DEST"
fi
