#!/bin/bash
# builds mapkit and S1's memfill (unchanged copy) with the NDK into $1 and pushes them to the phone
set -e; cd "$(dirname "$0")"; O=$1; mkdir -p $O; CC=$(ls ~/Library/Android/sdk/ndk/27.1.12297006/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android34-clang)
for t in mapkit memfill; do $CC -O2 -Wall -o $O/$t $t.c; done
export ANDROID_SERIAL=${ANDROID_SERIAL:?serial of Phone 3}; D=/data/local/tmp/gemma/npu-s2-map; adb shell mkdir -p $D/out; adb push $O/mapkit $O/memfill $D/
