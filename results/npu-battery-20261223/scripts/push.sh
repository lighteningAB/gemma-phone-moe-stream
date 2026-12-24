#!/usr/bin/env bash
# push.sh : puts the test on the phone (set ANDROID_SERIAL if more than one device is connected). Run build.sh first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"; HERE="$ROOT/results/npu-battery-20261223"; B="$ROOT/android/build/npu-battery"; D=/data/local/tmp/gemma/npu-battery
OMP="$(find "${ANDROID_NDK:-$HOME/Library/Android/sdk/ndk/27.1.12297006}/toolchains/llvm/prebuilt" -path '*aarch64/libomp.so' | head -1)"
adb shell "! grep -q battery-run /proc/\$(cat $D/pid 2>/dev/null)/cmdline 2>/dev/null" || { echo "a test is running on the phone" >&2; exit 1; }
adb shell mkdir -p $D/prompts $D/logs
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT; mkdir "$T/prompts"
cp "$HERE"/phone/* "$T/"; cp "$HERE/prompts/p600.txt" "$T/prompts/"; cp "$OMP" "$ROOT/android/build/hexagon-skel/v73/libggml-htp-v73.so" "$T/"
cp "$B/split-gate.stripped" "$T/split-gate"; cp "$B/battery-run.stripped" "$T/battery-run"
adb push --sync "$T/." "$D/" > /dev/null; adb shell "chmod 755 $D/split-gate $D/battery-run $D/*.sh"
(cd "$T" && find . -type f | sort | xargs md5 -r | sed 's/ \.\// /') > "$T.sum"; adb shell "cd $D && md5sum $(cd "$T" && find . -type f | sort | tr '\n' ' ')" | sed 's/  \.\// /' | diff - "$T.sum" && echo "pushed and verified: $(wc -l < "$T.sum" | tr -d ' ') files"; rm -f "$T.sum"
