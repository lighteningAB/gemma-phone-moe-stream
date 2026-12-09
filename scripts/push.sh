#!/usr/bin/env bash
# Usage: scripts/push.sh cpu|opencl[SUFFIX]   -> /data/local/tmp/gemma/<variant>/ (from build/android-<variant>)
set -euo pipefail
V="${1:?usage: $0 cpu|opencl}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="/data/local/tmp/gemma/$V"
ADB=(adb ${ANDROID_SERIAL:+-s "$ANDROID_SERIAL"})
"${ADB[@]}" shell "mkdir -p $DEST /data/local/tmp/gemma/models"
for b in llama-cli llama-bench llama-server llama-completion; do
  "${ADB[@]}" push "$ROOT/build/android-$V/bin/$b" "$DEST/$b"
done
"${ADB[@]}" shell "chmod 755 $DEST/*"
"${ADB[@]}" shell "ls -la $DEST"
