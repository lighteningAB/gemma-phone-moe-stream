#!/usr/bin/env bash
# push.sh : pushes the NPU idle-power test to /data/local/tmp/gemma/npu-idle (reuses binaries and shared scripts
# from results/npu-battery-20261223). Run results/npu-battery-20261223/scripts/build.sh first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HERE="$ROOT/results/npu-idle-20261224"
BASE_KIT="$ROOT/results/npu-battery-20261223"
B="$ROOT/android/build/npu-battery"
D=/data/local/tmp/gemma/npu-idle
OMP="$(find "${ANDROID_NDK:-$HOME/Library/Android/sdk/ndk/27.1.12297006}/toolchains/llvm/prebuilt" -path '*aarch64/libomp.so' | head -1)"

[ "$("$ROOT/scripts/hexagon-skel-stamp.sh")" = "$(cat "$ROOT/android/build/hexagon-skel/v73/libggml-htp-v73.so.stamp")" ] || { echo "DSP library stamp differs; rebuild v73 skel" >&2; exit 1; }
[ -f "$B/split-gate.stripped" ] && [ -f "$B/battery-run.stripped" ] || { echo "run results/npu-battery-20261223/scripts/build.sh first" >&2; exit 1; }
adb shell "! grep -q battery-run /proc/\$(cat $D/pid 2>/dev/null)/cmdline 2>/dev/null" || { echo "a test is running on the phone" >&2; exit 1; }
adb shell mkdir -p "$D/prompts" "$D/logs"

T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT; mkdir "$T/prompts"
for f in settings.sh status.sh stop.sh restore.sh; do cp "$BASE_KIT/phone/$f" "$T/"; done
cp "$HERE"/phone/* "$T/"
cp "$HERE/prompts/p40.txt" "$T/prompts/"
cp "$OMP" "$ROOT/android/build/hexagon-skel/v73/libggml-htp-v73.so" "$T/"
cp "$B/split-gate.stripped" "$T/split-gate"
cp "$B/battery-run.stripped" "$T/battery-run"

adb push --sync "$T/." "$D/" > /dev/null
adb shell "chmod 755 $D/split-gate $D/battery-run $D/*.sh"
(cd "$T" && find . -type f | sort | xargs md5 -r | sed 's/ \.\// /') > "$T.sum"
adb shell "cd $D && md5sum $(cd "$T" && find . -type f | sort | tr '\n' ' ')" | sed 's/  \.\// /' | diff - "$T.sum" && echo "pushed and verified: $(wc -l < "$T.sum" | tr -d ' ') files -> $D"
rm -f "$T.sum"
