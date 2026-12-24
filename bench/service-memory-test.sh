#!/usr/bin/env bash
# Does Android kill the engine service when another app needs memory, and how much slower does the model get?
# Loads the 26B in the engine app with its current settings, then sends the same short prompt: before, while
# tools/mem-filler holds memory, and after. Rules as bench/service-gpu-test.sh: battery <= 38.0 C at the start,
# MemAvailable floor 2,000,000 kB, never enters a PIN, opens no other app. Env: ANDROID_SERIAL (required), FILL_MIB (default 4096).
set -u
cd "$(dirname "$0")/.." || exit 1
: "${ANDROID_SERIAL:?}"; OUT=${OUT:-build/mem-test}; mkdir -p "$OUT"; PKG=dev.moeflash.engine; L=$OUT/logcat.txt
A() { adb "$@"; }
mem() { A shell "grep MemAvailable /proc/meminfo" | awk '{print $2}'; }
state() { echo "$1: service pid $(A shell pidof $PKG || echo GONE), oom_score_adj $(A shell "cat /proc/\$(pidof $PKG)/oom_score_adj" 2>/dev/null), MemAvailable $(mem) kB"; }
while T=$(A shell dumpsys battery | awk '/temperature/{print $2}'); [ "${T:-999}" -gt 380 ]; do echo "battery $T (/10 C), waiting"; sleep 30; done
A shell 'pgrep -f "[l]lama-"' | grep -q . && { echo "another job runs"; exit 3; }
[ "$(mem)" -ge 10000000 ] || { echo "not enough free memory to start: $(mem) kB"; exit 2; }
A logcat -c; adb logcat -v time > "$L" 2>/dev/null & LC=$!
trap 'A shell "pkill mem-filler"; A shell am start -n $PKG/.MainActivity --es action unload > /dev/null; kill $LC 2>/dev/null' EXIT
A shell am start -n $PKG/.MainActivity --es action load > /dev/null
for _ in $(seq 1 180); do grep -aqE "MoeEngine.*(model loaded|fail)" "$L" && break; sleep 1; done
grep -aE "MoeEngine.*(model loaded|fail)" "$L" | tail -1 | cut -c1-300; grep -aqE "MoeEngine.*model loaded" "$L" || { echo "the model did not load"; exit 5; }
chat() {
  A shell am start -n dev.moeflash.demo.chat/.ChatActivity --es prompt_b64 "$(base64 < bench/prompts/prose-turn.txt | tr -d '\n')" --ez raw true \
    --ei max_tokens 128 --ef temperature 0 --es tag "$1" --ez reset true > /dev/null
  for _ in $(seq 1 300); do grep -aqE "\[$1\] (done|error|collection cancelled)" "$L" && break; sleep 1; done
  grep -aE "\[$1\] (done|error|collection cancelled)" "$L" | tail -1 | cut -c1-330; state "$1"
}
state loaded
chat mem-before
A shell "/data/local/tmp/gemma/mem-filler ${FILL_MIB:-4096} 2000000 90" > "$OUT/filler.txt" & F=$!
for _ in $(seq 1 60); do grep -q holding "$OUT/filler.txt" && break; sleep 0.5; done
chat mem-under-pressure
wait $F; cat "$OUT/filler.txt"
chat mem-after
echo "killed by Android during the test:"; grep -aiE "lowmemorykiller|lmkd.*kill|am_kill|Killing [0-9]+:" "$L" | cut -c1-200 | tail -15
