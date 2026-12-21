#!/usr/bin/env bash
# Build the Hexagon NPU-side libraries (libggml-htp-<ver>.so, the "skels") from third_party/llama.cpp.
# Usage: scripts/build-hexagon-skel.sh [ver ...]     (default: v73 v75 v79 v81)
# Needs Docker (on a Mac: `colima start`) and the image below (Hexagon SDK 6.7.0.0, amd64; runs under Rosetta).
# Output: android/build/hexagon-skel/<ver>/libggml-htp-<ver>.so (git-ignored). The Android build picks them up
# from there. A version that fails to build is reported and skipped; the exit status is non-zero if any failed.
# Each version's output and work directories are deleted before it is built, and libggml-htp-<ver>.so.stamp is
# written next to the skel (scripts/hexagon-skel-stamp.sh: hash of the DSP sources, BASE, patch list, image);
# android/build-native.sh refuses to package a skel whose stamp does not match the current tree.
# Also writes android/build/hexagon-sdk-min: what the CPU side of ggml-hexagon needs from the SDK to build with the
# NDK on the Mac (android/build-native.sh): the SDK's incs/ headers, the FastRPC stub of htp/htp_iface.idl made by
# the SDK's qaic (gen/), and scripts/hexagon-sdk-min/hexagon_fun.cmake in place of the SDK's CMake helpers.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${HEXAGON_IMAGE:-ghcr.io/snapdragon-toolchain/arm64-android:v0.8}"
OUT="$ROOT/android/build/hexagon-skel"
VERS=("$@"); [ ${#VERS[@]} -gt 0 ] || VERS=(v73 v75 v79 v81)
[ -f "$ROOT/third_party/llama.cpp/ggml/src/ggml-hexagon/htp/CMakeLists.txt" ] || { echo "run scripts/apply-patches.sh first" >&2; exit 1; }
mkdir -p "$OUT"

echo "== sdk-min"
MIN=/repo/android/build/hexagon-sdk-min
docker run --rm --platform linux/amd64 -v "$ROOT:/repo" -w /repo "$IMAGE" bash -c "set -e
    rm -rf $MIN && mkdir -p $MIN/gen $MIN/build/cmake
    cp -r \$HEXAGON_SDK_ROOT/incs $MIN/
    cp /repo/scripts/hexagon-sdk-min/hexagon_fun.cmake $MIN/build/cmake/
    cd /repo/third_party/llama.cpp/ggml/src/ggml-hexagon
    \$HEXAGON_SDK_ROOT/ipc/fastrpc/qaic/bin/qaic -mdll -o $MIN/gen -I\$HEXAGON_SDK_ROOT/incs -I\$HEXAGON_SDK_ROOT/incs/stddef -Ihtp htp/htp_iface.idl
    rm -f $MIN/gen/htp_iface_skel.c
    sha256sum htp/htp_iface.idl | cut -d' ' -f1 > $MIN/gen/htp_iface.idl.sha256
    echo \$HEXAGON_SDK_ROOT > $MIN/SDK_VERSION"
ls "$ROOT/android/build/hexagon-sdk-min/gen"

STAMP="$("$ROOT/scripts/hexagon-skel-stamp.sh")"
built=(); failed=()
for V in "${VERS[@]}"; do
  echo "== $V"
  B="/repo/android/build/hexagon-skel-work/$V"
  rm -rf "${OUT:?}/$V" "$ROOT/android/build/hexagon-skel-work/$V"
  if docker run --rm --platform linux/amd64 -v "$ROOT:/repo" -w /repo "$IMAGE" bash -c "set -e
      S=/repo/third_party/llama.cpp/ggml/src/ggml-hexagon/htp
      mkdir -p $B
      cmake -S \$S -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE=\$S/cmake-toolchain.cmake -DCMAKE_INSTALL_LIBDIR=$B/out \
        -DHEXAGON_SDK_ROOT=\$HEXAGON_SDK_ROOT -DHEXAGON_TOOLS_ROOT=\$HEXAGON_TOOLS_ROOT \
        -DHEXAGON_HTP_DEBUG=OFF -DDSP_VERSION=$V -DPython3_EXECUTABLE=\$(command -v python3) \
        -DPREBUILT_LIB_DIR=toolv21_$V > $B/configure.log 2>&1 || { tail -30 $B/configure.log; exit 1; }
      cmake --build $B -j\$(nproc) > $B/build.log 2>&1 || { tail -30 $B/build.log; exit 1; }
      cmake --install $B > /dev/null"; then
    mkdir -p "$OUT/$V"
    cp "$ROOT/android/build/hexagon-skel-work/$V/out/libggml-htp-$V.so" "$OUT/$V/"
    echo "$STAMP" > "$OUT/$V/libggml-htp-$V.so.stamp"
    ls -l "$OUT/$V/libggml-htp-$V.so"
    built+=("$V")
  else
    failed+=("$V")
  fi
done
echo "built: ${built[*]:-none}"
[ ${#failed[@]} -eq 0 ] || { echo "failed: ${failed[*]}" >&2; exit 1; }
# the sources must not have changed while the skels were built
[ "$STAMP" = "$("$ROOT/scripts/hexagon-skel-stamp.sh")" ] || { echo "error: DSP sources changed during the build; rerun" >&2; exit 1; }
