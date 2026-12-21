#!/bin/bash
# Runs inside the snapdragon container: CPU-side Android build with the Hexagon backend (no skels), into /repo/build/android-hexagon
set -e
B=/repo/build/android-hexagon
F="-march=armv8.7a+fp16+dotprod+i8mm -D_GNU_SOURCE"
cmake -S /repo/third_party/llama.cpp -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 \
  -DCMAKE_C_FLAGS="$F" -DCMAKE_CXX_FLAGS="$F" \
  -DHEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT -DHEXAGON_TOOLS_ROOT=$HEXAGON_TOOLS_ROOT -DPREBUILT_LIB_DIR=android_aarch64 \
  -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_HEXAGON=ON -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF > $B.cfg.log 2>&1 || { tail -40 $B.cfg.log; exit 1; }
cmake --build $B -j$(nproc) --target llama-completion llama-bench 2>&1 | tail -5
