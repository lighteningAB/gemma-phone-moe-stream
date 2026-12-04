#!/usr/bin/env bash
# Builds libmoeflash_jni.so (arm64-v8a, Release, CPU only) and copies it into
# engine-service/src/main/jniLibs so Gradle packages it. Run before ./gradlew assembleDebug.
# Env: ANDROID_HOME or ANDROID_SDK (default ~/Library/Android/sdk), NDK_VERSION, ANDROID_NDK, JOBS
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SDK="${ANDROID_HOME:-${ANDROID_SDK:-$HOME/Library/Android/sdk}}"
NDK_VERSION="${NDK_VERSION:-27.1.12297006}"
NDK="${ANDROID_NDK:-$SDK/ndk/$NDK_VERSION}"
TC="$NDK/build/cmake/android.toolchain.cmake"
[ -f "$TC" ] || { echo "NDK toolchain not found: $TC" >&2; exit 1; }
[ -d "$HERE/../third_party/llama.cpp" ] || { echo "run scripts/apply-patches.sh first" >&2; exit 1; }

BUILD="$HERE/build/native-arm64-v8a"
OUT="$HERE/engine-service/src/main/jniLibs/arm64-v8a"
cmake -S "$HERE/engine-service/src/main/cpp" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$TC" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 \
  -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON
cmake --build "$BUILD" -j "${JOBS:-$(getconf _NPROCESSORS_ONLN)}" --target moeflash_jni
mkdir -p "$OUT"
STRIP="$(ls "$NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip | head -1)"
"$STRIP" --strip-unneeded -o "$OUT/libmoeflash_jni.so" "$BUILD/libmoeflash_jni.so"
# ggml's OpenMP runtime: CMake links the NDK's shared libomp.so, so it ships next to the JNI library
OMP="$(ls "$NDK"/toolchains/llvm/prebuilt/*/lib/clang/*/lib/linux/aarch64/libomp.so | head -1)"
cp "$OMP" "$OUT/libomp.so"
ls -la "$OUT"
