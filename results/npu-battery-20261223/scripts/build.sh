#!/usr/bin/env bash
# Builds split-gate and battery-run (arm64) into android/build/npu-battery. Same flags as android/build-native.sh.
# Needs third_party/llama.cpp at t3/npu-s1-c2-llama (e4eb994c), android/build/hexagon-sdk-min, android/build/hexagon-skel
# and third_party/opencl (see docs of the NPU build). Usage: build.sh [target...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"; SRC="$ROOT/results/npu-battery-20261223/src"; B="$ROOT/android/build/npu-battery"
[ "$("$ROOT/scripts/hexagon-skel-stamp.sh")" = "$(cat "$ROOT/android/build/hexagon-skel/v73/libggml-htp-v73.so.stamp")" ] || { echo "DSP library stamp differs" >&2; exit 1; }
NDK="${ANDROID_NDK:-$HOME/Library/Android/sdk/ndk/27.1.12297006}"
cmake -S "$SRC" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
  -DMOEFLASH_OPENCL=ON -DMOEFLASH_OPENCL_INCLUDE="$ROOT/third_party/opencl/install/include" -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16 \
  -DMOEFLASH_HEXAGON=ON -DMOEFLASH_HEXAGON_SDK="$ROOT/android/build/hexagon-sdk-min" > "$B.cmake.log" 2>&1 || { tail -30 "$B.cmake.log" >&2; exit 1; }
T=("$@"); [ $# -gt 0 ] || T=(split-gate battery-run)
cmake --build "$B" --target "${T[@]}"
BIN="$(ls -d "$NDK"/toolchains/llvm/prebuilt/*/bin | head -1)"
for t in "${T[@]}"; do "$BIN/llvm-strip" -o "$B/$t.stripped" "$B/$t"; ls -la "$B/$t.stripped"; done
