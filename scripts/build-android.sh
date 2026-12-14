#!/usr/bin/env bash
# Build llama.cpp for Android arm64-v8a. Usage: scripts/build-android.sh cpu|opencl
# Env: NDK_VERSION (default 27.1.12297006), ANDROID_SDK (default ~/Library/Android/sdk), JOBS
#      ARM_ARCH: -march value for the ggml CPU backend, e.g. armv8.6-a+dotprod+i8mm+fp16. Without it the
#                NDK default (armv8-a) is used and the binary contains no dotprod / i8mm kernels.
#      TARGETS:  build targets, space separated (default: the tools, llama-moe-hybrid, llama-moe-session, moe-gpupack)
#      SUFFIX:   appended to the build dir name (build/android-<variant><SUFFIX>), to keep builds side by side
set -euo pipefail
VARIANT="${1:?usage: $0 cpu|opencl}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${ANDROID_SDK:-$HOME/Library/Android/sdk}"
NDK_VERSION="${NDK_VERSION:-27.1.12297006}"
NDK="${ANDROID_NDK:-$SDK/ndk/$NDK_VERSION}"
TC="$NDK/build/cmake/android.toolchain.cmake"
LLAMA="$ROOT/third_party/llama.cpp"
[ -f "$TC" ] || { echo "NDK toolchain not found: $TC" >&2; exit 1; }

COMMON=(-G Ninja -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_TOOLCHAIN_FILE="$TC" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=ON
  -DLLAMA_MOE_FLASH_DIR="$ROOT/engine/moe-flash")

case "$VARIANT" in
  cpu) EXTRA=() ;;
  opencl)
    # OpenCL headers + ICD loader are built for the NDK into third_party/opencl/install
    # (NOT copied into the NDK sysroot, so nothing outside the repo is modified).
    DEPS="$ROOT/third_party/opencl"
    PFX="$DEPS/install"
    if [ ! -f "$PFX/lib/libOpenCL.so" ]; then
      mkdir -p "$PFX/include"
      cp -r "$DEPS/OpenCL-Headers/CL" "$PFX/include/"
      cmake -S "$DEPS/OpenCL-ICD-Loader" -B "$DEPS/icd-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE="$TC" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=24 -DANDROID_STL=c++_shared \
        -DOPENCL_ICD_LOADER_HEADERS_DIR="$PFX/include" -DBUILD_TESTING=OFF
      cmake --build "$DEPS/icd-build"
      mkdir -p "$PFX/lib"; cp "$DEPS/icd-build/libOpenCL.so" "$PFX/lib/"
    fi
    EXTRA=(-DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PFX/include" -DOpenCL_LIBRARY="$PFX/lib/libOpenCL.so") ;;
  *) echo "variant must be cpu or opencl" >&2; exit 1 ;;
esac

[ -z "${ARM_ARCH:-}" ] || EXTRA+=(-DGGML_CPU_ARM_ARCH="$ARM_ARCH")
# CMAKE_EXTRA: more cmake -D options, space separated, e.g. CMAKE_EXTRA="-DGGML_OPENCL_PROFILING=ON"
[ -z "${CMAKE_EXTRA:-}" ] || EXTRA+=(${CMAKE_EXTRA})
BUILD="$ROOT/build/android-$VARIANT${SUFFIX:-}"
cmake -S "$LLAMA" -B "$BUILD" "${COMMON[@]}" ${EXTRA[@]+"${EXTRA[@]}"}
cmake --build "$BUILD" -j "${JOBS:-$(sysctl -n hw.ncpu)}" --target ${TARGETS:-llama-cli llama-bench llama-server llama-completion moe-repack fa-bench llama-moe-hybrid llama-moe-session moe-gpupack}
ls -la "$BUILD/bin/"
