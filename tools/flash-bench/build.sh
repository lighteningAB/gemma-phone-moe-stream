#!/usr/bin/env bash
# Usage: tools/flash-bench/build.sh host|android   -> tools/flash-bench/build/flash-bench-{host,android}
# Env: NDK_VERSION (default 27.1.12297006), ANDROID_SDK (default ~/Library/Android/sdk), ANDROID_NDK
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$DIR/build"; mkdir -p "$OUT"
SRC="$DIR/flash_bench.cpp"
case "${1:-}" in
  host)
    "${CXX:-clang++}" -std=c++17 -O2 -Wall -Wextra -pthread -o "$OUT/flash-bench-host" "$SRC"
    echo "built $OUT/flash-bench-host" ;;
  android)
    SDK="${ANDROID_SDK:-$HOME/Library/Android/sdk}"
    NDK="${ANDROID_NDK:-$SDK/ndk/${NDK_VERSION:-27.1.12297006}}"
    TCB="$NDK/toolchains/llvm/prebuilt/$(ls "$NDK/toolchains/llvm/prebuilt" | head -1)/bin"
    [ -x "$TCB/aarch64-linux-android28-clang++" ] || { echo "NDK clang not found under $TCB" >&2; exit 1; }
    "$TCB/aarch64-linux-android28-clang++" -std=c++17 -O2 -Wall -Wextra -static-libstdc++ -static \
      -o "$OUT/flash-bench-android" "$SRC" 2>/dev/null \
    || "$TCB/aarch64-linux-android28-clang++" -std=c++17 -O2 -Wall -Wextra -static-libstdc++ \
      -o "$OUT/flash-bench-android" "$SRC"
    echo "built $OUT/flash-bench-android" ;;
  *) echo "usage: $0 host|android" >&2; exit 2 ;;
esac
