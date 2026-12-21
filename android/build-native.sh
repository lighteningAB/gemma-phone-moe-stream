#!/usr/bin/env bash
# Builds libmoeflash_jni.so (arm64-v8a, Release, OpenCL backend loaded at run time) and copies it into
# engine-service/src/main/jniLibs so Gradle packages it. Run before ./gradlew assembleDebug.
# Also builds the shell test driver moeflash-core-test (same native code, not packaged) into $BUILD.
# Env: ANDROID_HOME or ANDROID_SDK (default ~/Library/Android/sdk), NDK_VERSION, ANDROID_NDK, JOBS
#      OPENCL=0: CPU-only library (no OpenCL backend at all). Default 1.
#      HEXAGON=0: no Hexagon NPU backend and no DSP libraries in the APK. Default 1: needs the output of
#                 scripts/build-hexagon-skel.sh (android/build/hexagon-sdk-min and hexagon-skel/<ver>/); the
#                 skels libggml-htp-v73/v75/v79/v81.so are copied into jniLibs next to libmoeflash_jni.so (the
#                 app extracts native libraries at install, see engine-service/build.gradle.kts).
#      ARM_ARCH: -march for the ggml CPU backend (default armv8.6-a+dotprod+i8mm+fp16, as the prod shell builds;
#                ARM_ARCH= (empty) for the NDK default)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
SDK="${ANDROID_HOME:-${ANDROID_SDK:-$HOME/Library/Android/sdk}}"
NDK_VERSION="${NDK_VERSION:-27.1.12297006}"
NDK="${ANDROID_NDK:-$SDK/ndk/$NDK_VERSION}"
TC="$NDK/build/cmake/android.toolchain.cmake"
[ -f "$TC" ] || { echo "NDK toolchain not found: $TC" >&2; exit 1; }
[ -d "$ROOT/third_party/llama.cpp" ] || { echo "run scripts/apply-patches.sh first" >&2; exit 1; }
OPENCL="${OPENCL:-1}"
ARM_ARCH="${ARM_ARCH-armv8.6-a+dotprod+i8mm+fp16}"
HEXAGON="${HEXAGON:-1}"
SKELS="$HERE/build/hexagon-skel"

EXTRA=()
if [ "$OPENCL" = 1 ]; then
  # only the headers are needed (the library is opened at run time); scripts/build-android.sh opencl installs them
  INC="$ROOT/third_party/opencl/install/include"
  if [ ! -f "$INC/CL/cl.h" ]; then
    [ -f "$ROOT/third_party/opencl/OpenCL-Headers/CL/cl.h" ] || { echo "OpenCL headers not found (third_party/opencl)" >&2; exit 1; }
    mkdir -p "$INC" && cp -r "$ROOT/third_party/opencl/OpenCL-Headers/CL" "$INC/"
  fi
  EXTRA+=(-DMOEFLASH_OPENCL=ON -DMOEFLASH_OPENCL_INCLUDE="$INC")
else
  EXTRA+=(-DMOEFLASH_OPENCL=OFF)
fi
[ -z "$ARM_ARCH" ] || EXTRA+=(-DGGML_CPU_ARM_ARCH="$ARM_ARCH")
if [ "$HEXAGON" = 1 ]; then
  [ -f "$SKELS/v73/libggml-htp-v73.so" ] || { echo "no v73 skel in $SKELS: run scripts/build-hexagon-skel.sh (or HEXAGON=0)" >&2; exit 1; }
  EXTRA+=(-DMOEFLASH_HEXAGON=ON -DMOEFLASH_HEXAGON_SDK="$HERE/build/hexagon-sdk-min")
else
  EXTRA+=(-DMOEFLASH_HEXAGON=OFF)
fi

BUILD="$HERE/build/native-arm64-v8a"
OUT="$HERE/engine-service/src/main/jniLibs/arm64-v8a"
cmake -S "$HERE/engine-service/src/main/cpp" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$TC" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 \
  -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON "${EXTRA[@]}"
cmake --build "$BUILD" -j "${JOBS:-$(getconf _NPROCESSORS_ONLN)}" --target moeflash_jni moeflash-core-test
mkdir -p "$OUT"
BIN="$(ls -d "$NDK"/toolchains/llvm/prebuilt/*/bin | head -1)"
"$BIN/llvm-strip" --strip-unneeded -o "$OUT/libmoeflash_jni.so" "$BUILD/libmoeflash_jni.so"
# ggml's OpenMP runtime: CMake links the NDK's shared libomp.so, so it ships next to the JNI library
OMP="$(ls "$NDK"/toolchains/llvm/prebuilt/*/lib/clang/*/lib/linux/aarch64/libomp.so | head -1)"
cp "$OMP" "$OUT/libomp.so"
# NPU-side libraries (Hexagon ELF, not stripped here or by Gradle); a version the toolchain did not build is left out
rm -f "$OUT"/libggml-htp-*.so
if [ "$HEXAGON" = 1 ]; then
  for V in v73 v75 v79 v81; do
    if [ -f "$SKELS/$V/libggml-htp-$V.so" ]; then cp "$SKELS/$V/libggml-htp-$V.so" "$OUT/"; else echo "warning: no $V skel" >&2; fi
  done
fi
# Only system libraries and the bundled libomp.so may be load-time dependencies: OpenCL, FastRPC (libcdsprpc.so)
# and every other vendor library are opened at run time, or the app would not start on a phone without them
NEEDED="$("$BIN/llvm-readelf" -d "$OUT/libmoeflash_jni.so" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')"
echo "$NEEDED"
for L in $NEEDED; do
  case "$L" in
    libc.so|libm.so|libdl.so|liblog.so|libomp.so) ;;
    *) echo "error: libmoeflash_jni.so needs $L at load time" >&2; exit 1 ;;
  esac
done
ls -la "$OUT" "$BUILD/moeflash-core-test"
