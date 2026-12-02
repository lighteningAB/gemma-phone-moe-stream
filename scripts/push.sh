#!/usr/bin/env bash
# Run on device with: cd $DEST && LD_LIBRARY_PATH=. ./llama-cli ...
# Usage: scripts/push.sh cpu|opencl   -> /data/local/tmp/gemma/<variant>/
set -euo pipefail
V="${1:?usage: $0 cpu|opencl}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="/data/local/tmp/gemma/$V"
ADB=(adb ${ANDROID_SERIAL:+-s "$ANDROID_SERIAL"})
"${ADB[@]}" shell "mkdir -p $DEST /data/local/tmp/gemma/models"
for b in llama-cli llama-bench llama-server; do
  "${ADB[@]}" push "$ROOT/build/android-$V/bin/$b" "$DEST/$b"
done
# binaries link libomp.so dynamically (NDK OpenMP runtime); not present on device
NDK="${ANDROID_NDK:-${ANDROID_SDK:-$HOME/Library/Android/sdk}/ndk/${NDK_VERSION:-27.1.12297006}}"
OMP="$(find "$NDK/toolchains/llvm/prebuilt" -name libomp.so -path '*aarch64*' | head -1)"
"${ADB[@]}" push "$OMP" "$DEST/libomp.so"
"${ADB[@]}" shell "chmod 755 $DEST/*"
"${ADB[@]}" shell "ls -la $DEST"
