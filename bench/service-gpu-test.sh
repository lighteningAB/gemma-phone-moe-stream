#!/usr/bin/env bash
# Gate 9: the engine service with the GPU prompt path (hybrid session in the JNI layer), on the phone.
# NOT RUN by the agent that wrote it: installing and starting the apps needs the phone owner's go-ahead.
# One step per call, in this order:
#   bench/service-gpu-test.sh check     gates + files on the phone + local APK md5s (read-only; no app touched)
#   bench/service-gpu-test.sh install   adb install -r engine-service + demo-chat (debug APKs of android/)
#   bench/service-gpu-test.sh setup     unlock (wm dismiss-keyguard only), settings as gate 8 (prepacked 26B, k 6,
#                                       GPU prompt Auto, expert file next to the model), logcat capture, load
#   bench/service-gpu-test.sh long      long-research-q raw, 64 tokens, greedy (expect: GPU, ubatch 512)
#   bench/service-gpu-test.sh short     prose-turn raw, 64 tokens (expect: CPU, short)
#   bench/service-gpu-test.sh trim      am send-trim-memory (expect: onTrimMemory ... GPU model released)
#   bench/service-gpu-test.sh off       GPU prompt Off, unload, load, long again (expect: CPU, gpu-off)
#   bench/service-gpu-test.sh restore   settings back to the defaults (GPU Auto, k 8, auto paths), unload
#   bench/service-gpu-test.sh report    the expected log lines found / missing in the capture
# Env: SERIAL or ANDROID_SERIAL (required). OUT (default build/service-gpu-test). The phone rules of the project
# apply: battery <= 38.0 C before each model step, MemAvailable >= 6,000,000 kB, one job at a time, no 26B process on
# the Mac, stop the series once the GPU zone passed 105 C twice (zone trace in $OUT/zt-<step>.tsv). No temperature
# override exists in the service. Never enter a PIN.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
S="${SERIAL:-${ANDROID_SERIAL:?set SERIAL or ANDROID_SERIAL}}"
OUT="${OUT:-build/service-gpu-test}"; mkdir -p "$OUT"
A() { adb -s "$S" "$@"; }
PKG=dev.moeflash.engine
M=/data/local/tmp/gemma/models
MODEL=$M/gemma-4-26B_q4_0-it.prepacked-4x8.gguf
STAGE=$M/gemma-4-26B_q4_0-it.experts-adreno-trans4ns.bin   # what Settings.stageFileFor() derives for MODEL
APK_E=android/engine-service/build/outputs/apk/debug/engine-service-debug.apk
APK_C=android/demo-chat/build/outputs/apk/debug/demo-chat-debug.apk
HOT="$OUT/gpu-hot.count"

gates() {   # battery <= 38.0 C, memory, no other job, no Mac 26B, hot counter
  [ "$(cat "$HOT" 2>/dev/null || echo 0)" -ge 2 ] && { echo "GPU zone passed 105 C twice: series stopped"; exit 4; }
  while :; do
    T=$(A shell dumpsys battery | awk '/temperature/{print $2}')
    [ "${T:-999}" -le 380 ] && break
    echo "battery $T (/10 C) > 38.0 C, waiting"; sleep 30
  done
  MEM=$(A shell cat /proc/meminfo | awk '/MemAvailable/{print $2}')
  [ "$MEM" -ge 6000000 ] || { echo "MemAvailable $MEM kB < 6000000: not started"; exit 2; }
  pgrep -f 'gemma-4-26B|gemma-4-26b' > /dev/null && { echo "a 26B process runs on the Mac: not started"; exit 3; }
  A shell pidof llama-completion llama-cli llama-bench llama-moe-hybrid llama-moe-session moe-gpupack moeflash-core-test | grep -q . \
    && { echo "another job runs on the phone: not started"; exit 3; }
  echo "gates ok: battery $T, MemAvailable $MEM kB"
}

zone_trace() {   # $1 = step; GPU zones (type gpu*) every 0.1 s until killed; prints the PID of the adb process
  A shell 'Z=""; for z in /sys/class/thermal/thermal_zone*; do read t < $z/type; case $t in gpu*) Z="$Z $z/temp";; esac; done
           while :; do read u _ < /proc/uptime; s=$u; for p in $Z; do read t < $p; s="$s $t"; done; echo "$s"; sleep 0.1; done' \
    > "$OUT/zt-$1.tsv" 2>/dev/null &
  echo $!
}

zone_check() {   # $1 = step: max GPU zone of the trace; counts runs over 105 C
  MX=$(awk '{for(i=2;i<=NF;i++) if($i>m) m=$i} END{printf "%.1f", m/1000}' "$OUT/zt-$1.tsv")
  echo "$1: GPU zone max $MX C (0.1 s trace)"
  awk -v m="$MX" 'BEGIN{exit !(m > 105.0)}' && echo $(( $(cat "$HOT" 2>/dev/null || echo 0) + 1 )) > "$HOT"
}

chat() {   # $1 = tag, $2 = prompt file, $3 = max tokens; waits for the job to end (done or error), at most 10 min
  local tag=$1 f=$2 n=$3
  gates
  local zp; zp=$(zone_trace "$tag")
  A shell am start -n dev.moeflash.demo.chat/.ChatActivity --es prompt_b64 "$(base64 < "$f" | tr -d '\n')" \
    --ez raw true --ei max_tokens "$n" --ef temperature 0 --es tag "$tag" --ez reset true > /dev/null
  for _ in $(seq 1 600); do
    grep -q "\[$tag\] \(done\|error\)" "$OUT/logcat.txt" && break
    sleep 1
  done
  kill "$zp" 2>/dev/null
  zone_check "$tag"
  grep -E "\[$tag\]|prompt:|moe-hybrid:|job [0-9]+ (done|failed)" "$OUT/logcat.txt" | tail -12
}

case "${1:-}" in
  check)
    echo "local: engine-service $(unzip -p "$APK_E" lib/arm64-v8a/libmoeflash_jni.so | md5 -q) (libmoeflash_jni.so in the APK), demo-chat $(md5 -q "$APK_C")"
    A shell "ls -l $MODEL $STAGE; grep -i opencl /vendor/etc/public.libraries.txt; ls -l /vendor/lib64/libOpenCL.so; dumpsys battery | grep temperature; grep MemAvailable /proc/meminfo; pidof $PKG dev.moeflash.demo.chat || echo 'apps not running'"
    A shell dumpsys package $PKG | grep -E "versionCode|lastUpdateTime|usesOptionalNativeLibraries|libOpenCL" || echo "$PKG not installed";;
  install)
    A install -r "$APK_E" && A install -r "$APK_C"
    A shell dumpsys package $PKG | grep -iE "lastUpdateTime|libOpenCL";;
  setup)
    A shell wm dismiss-keyguard
    A logcat -c
    A logcat -v time -s 'MoeEngine:*' 'MoeDemo:*' 'moeflash-jni:*' 'moeflash-native:*' 'llama:*' 'AndroidRuntime:E' > "$OUT/logcat.txt" 2>&1 &
    echo $! > "$OUT/logcat.pid"
    A shell am start -n $PKG/.MainActivity --es action set --es gpu_prompt auto --ei k 6 --es model_path "$MODEL" --es stage_path "" > /dev/null
    sleep 2
    gates
    A shell am start -n $PKG/.MainActivity --es action load > /dev/null
    for _ in $(seq 1 120); do grep -qE "model loaded|load: " "$OUT/logcat.txt" && break; sleep 1; done
    grep -E "OpenCL|GPU prompt reading|model loaded|load: |ggml_opencl" "$OUT/logcat.txt" | tail -8;;
  long)  chat svc-app-long bench/prompts/long-research-q.txt 64;;
  short) chat svc-app-short bench/prompts/prose-turn.txt 64;;
  trim)
    A shell am send-trim-memory $PKG RUNNING_LOW; sleep 2
    grep -E "onTrimMemory" "$OUT/logcat.txt" | tail -2;;
  off)
    A shell am start -n $PKG/.MainActivity --es action set --es gpu_prompt off > /dev/null
    A shell am start -n $PKG/.MainActivity --es action unload > /dev/null; sleep 3
    gates
    A shell am start -n $PKG/.MainActivity --es action load > /dev/null; sleep 10
    chat svc-app-long-off bench/prompts/long-research-q.txt 64;;
  restore)
    A shell am start -n $PKG/.MainActivity --es action set --es gpu_prompt auto --ei k 8 --es model_path "" --es stage_path "" > /dev/null
    A shell am start -n $PKG/.MainActivity --es action unload > /dev/null
    kill "$(cat "$OUT/logcat.pid" 2>/dev/null)" 2>/dev/null; echo "logcat capture stopped: $OUT/logcat.txt";;
  report)
    L="$OUT/logcat.txt"
    chk() { if grep -qE "$2" "$L"; then echo "found    $1"; else echo "MISSING  $1"; fi; }
    chk "OpenCL loaded at library load"            "moeflash-jni.*OpenCL loaded from libOpenCL.so \(36 functions\)"
    chk "GPU side available after load"           "MoeEngine.*GPU prompt reading: Auto, available"
    chk "Adreno device selected"                  "ggml_opencl: (selected platform|device: ).*"
    chk "long: session routed to the GPU"         "moe-hybrid: chunk [0-9]+ tokens: GPU \(gpu\), threshold [0-9]+, ubatch 512"
    chk "long: route line of the service"         "job [0-9]+ prompt: gpu, ubatch 512"
    chk "long: demo-chat got the answer"          "\[svc-app-long\] done reason="
    chk "short: CPU route"                         "moe-hybrid: chunk [0-9]+ tokens: CPU \(short\)"
    chk "short: demo-chat got the answer"         "\[svc-app-short\] done reason="
    chk "trim: model G released"                  "onTrimMemory\([0-9]+\): GPU model released"
    chk "off: CPU route (gpu-off)"                "moe-hybrid: chunk [0-9]+ tokens: CPU \(gpu-off\)"
    echo "negatives (any hit needs a look):"
    grep -nE "GPU zone unknown|GPU prompt path failed|not available|heat|FATAL|AndroidRuntime|memory guard|code -4|code -5" "$L" | head -20;;
  *) sed -n 2,22p "$0"; exit 1;;
esac
