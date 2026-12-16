#!/usr/bin/env bash
# Gate 9: the engine service with the GPU prompt path (hybrid session in the JNI layer), on the phone.
# One step per call, in this order:
#   bench/service-gpu-test.sh check     gates + files on the phone + local APK md5s (read-only; no app touched)
#   bench/service-gpu-test.sh install   adb install -r engine-service + demo-chat (debug APKs of android/)
#   bench/service-gpu-test.sh setup     unlock (wm dismiss-keyguard only), settings as gate 8 (prepacked 26B, k 6,
#                                       GPU prompt Auto, expert file next to the model), logcat capture, load
#   bench/service-gpu-test.sh long      long-research-q raw, 64 tokens, greedy (expect: GPU, ubatch 512)
#   bench/service-gpu-test.sh short     prose-turn raw, 64 tokens (expect: CPU, short)
#   bench/service-gpu-test.sh trim      am send-trim-memory (expect: onTrimMemory ... GPU model released)
#   bench/service-gpu-test.sh off       GPU prompt Off, unload, load, long again (expect: CPU, gpu-off)
#   bench/service-gpu-test.sh defaults  service defaults (k 8, plain GGUF): long with GPU Auto
#   bench/service-gpu-test.sh defaults-off  the same with GPU Off (CPU reference)
#   bench/service-gpu-test.sh b2b       3 long prompts back to back (route per prompt: gpu / cpu hot)
#   bench/service-gpu-test.sh cancel    long prompt cancelled ~10 s into the GPU read, then the same prompt again
#   bench/service-gpu-test.sh warm      k 8 GPU job, then the same prompt when the GPU zone first reads 44-50 C (1 s poll)
#   bench/service-gpu-test.sh restore   settings back to the defaults (GPU Auto, k 8, auto paths), unload
#   bench/service-gpu-test.sh report    the expected log lines found / missing in the capture
# Env: SERIAL or ANDROID_SERIAL (required). OUT (default build/service-gpu-test). The phone rules of the project
# apply: battery <= 38.0 C before each model step, MemAvailable >= 4,000,000 kB (model loaded), one job at a time, no 26B process on
# the Mac, stop the series once the GPU zone passed 105 C twice (zone trace in $OUT/zt-<step>.tsv). No temperature
# override exists in the service. Never enter a PIN. COOL_GPU_C=N: before a model step also wait until the GPU zone is
# <= N C (the policy sends a prompt to the CPU above 51 C; a step that must test the GPU route needs a cool start).
# WARM_HI_C / WARM_LO_C (step warm): poll the GPU zone every ~1 s and start when it first reads <= HI, if >= LO.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
S="${SERIAL:-${ANDROID_SERIAL:?set SERIAL or ANDROID_SERIAL}}"
OUT="${OUT:-build/service-gpu-test}"; mkdir -p "$OUT"
A() { adb -s "$S" "$@"; }   # background jobs call adb directly, so that $! is the adb process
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
  # the service keeps the 26B loaded between steps (RSS ~7.6 GB, MemAvailable ~4.8 GB after load), so the gate is
  # 4,000,000 kB (twice the 2,000,000 kB floor; the session's own guard stops a GPU read below 2,500,000 kB)
  [ "$MEM" -ge "${MIN_MEM_KB:-4000000}" ] || { echo "MemAvailable $MEM kB < ${MIN_MEM_KB:-4000000}: not started"; exit 2; }
  pgrep -f 'gemma-4-26B|gemma-4-26b' > /dev/null && { echo "a 26B process runs on the Mac: not started"; exit 3; }
  A shell pidof llama-completion llama-cli llama-bench llama-moe-hybrid llama-moe-session moe-gpupack moeflash-core-test | grep -q . \
    && { echo "another job runs on the phone: not started"; exit 3; }
  if [ -n "${COOL_GPU_C:-}" ]; then   # optional: wait until every GPU zone is <= COOL_GPU_C (a cool start for the GPU route)
    while :; do
      G=$(A shell 'm=0; for z in /sys/class/thermal/thermal_zone*; do read t < $z/type; case $t in gpu*) read v < $z/temp; [ $v -gt $m ] && m=$v;; esac; done; echo $m')
      [ "$((G / 1000))" -le "$COOL_GPU_C" ] && break
      echo "GPU zone $((G / 1000)) C > $COOL_GPU_C C, waiting"; sleep 30
    done
  fi
  if [ -n "${WARM_HI_C:-}" ]; then   # warm start: poll every ~1 s, go when the GPU zone first reads <= WARM_HI_C;
                                     # refuse (exit 5) if that first reading is below WARM_LO_C or none came in 180 s
    G=999999; WT0=$(date +%s)
    while [ "$((G / 1000))" -gt "$WARM_HI_C" ]; do
      [ $(( $(date +%s) - WT0 )) -gt 180 ] && { echo "warm poll: zone still $((G / 1000)) C after 180 s: not started"; exit 5; }
      sleep 1
      G=$(A shell 'm=0; for z in /sys/class/thermal/thermal_zone*; do read t < $z/type; case $t in gpu*) read v < $z/temp; [ $v -gt $m ] && m=$v;; esac; done; echo $m')
      echo "warm poll $(date +%T): GPU zone $G" >> "$OUT/warm-poll.log"
    done
    [ "$((G / 1000))" -ge "${WARM_LO_C:-44}" ] || { echo "warm poll: first reading <= $WARM_HI_C C was $G (< ${WARM_LO_C:-44} C): not started"; exit 5; }
    echo "warm poll: start at GPU zone $G (milli-C)"
  fi
  echo "gates ok: battery $T, MemAvailable $MEM kB${COOL_GPU_C:+, GPU zone <= $COOL_GPU_C C}"
}

zone_trace() {   # $1 = step; every 0.1 s until killed: "uptime G <gpu zones> C <cpu zones> F <policy scaling_max_freq> M <MemAvailable kB>"
                 # first line "# fmax <policy cpuinfo_max_freq>"; prints the PID of the adb process
  adb -s "$S" shell 'G=""; C=""; for z in /sys/class/thermal/thermal_zone*; do read t < $z/type; case $t in gpu*) G="$G $z/temp";; cpu-*) C="$C $z/temp";; esac; done
           P=$(ls -d /sys/devices/system/cpu/cpufreq/policy*); s="# fmax"; for p in $P; do read f < $p/cpuinfo_max_freq; s="$s $f"; done; echo "$s"
           while :; do read u _ < /proc/uptime; s="$u G"; for p in $G; do read t < $p; s="$s $t"; done; s="$s C"
             for p in $C; do read t < $p; s="$s $t"; done; s="$s F"; for p in $P; do read f < $p/scaling_max_freq; s="$s $f"; done
             while read k v _; do [ "$k" = MemAvailable: ] && break; done < /proc/meminfo; echo "$s M $v"; sleep 0.1; done' \
    > "$OUT/zt-$1.tsv" 2>/dev/null &
  echo $!
}

zone_check() {   # $1 = step: GPU / CPU zone max, throttled (a policy's scaling_max_freq below cpuinfo_max_freq), MemAvailable
                 # min of the trace; counts runs whose GPU zone passed 105 C
  local L
  L=$(awk '/^# fmax/{for(i=3;i<=NF;i++) fm[i-2]=$i; next}
           {sec=""; j=0; for(i=2;i<=NF;i++){ if($i=="G"||$i=="C"||$i=="F"||$i=="M"){sec=$i; j=0; continue}
              j++; if(sec=="G"&&$i>g) g=$i; if(sec=="C"&&$i>c) c=$i; if(sec=="F"&&$i<fm[j]) th=1; if(sec=="M"&&(m==""||$i<m)) m=$i }}
           END{printf "%.1f %.1f %s %d", g/1000, c/1000, th?"yes":"no", m}' "$OUT/zt-$1.tsv")
  set -- "$1" $L
  echo "$1: GPU zone max $2 C, CPU zone max $3 C, throttled=$4, MemAvailable min $5 kB (0.1 s trace)"
  [ "${5:-0}" -lt 2000000 ] && echo "$1: WARNING MemAvailable went below the 2,000,000 kB floor"
  awk -v m="$2" 'BEGIN{exit !(m > 105.0)}' && echo $(( $(cat "$HOT" 2>/dev/null || echo 0) + 1 )) > "$HOT"
  return 0
}

chat() {   # $1 = tag, $2 = prompt file, $3 = max tokens, $4.. = more am extras; waits for the job to end (done or
           # error), at most 10 min
  local tag=$1 f=$2 n=$3; shift 3
  gates
  local zp; zp=$(zone_trace "$tag")
  local n0; n0=$(grep -acE "\[$tag\] (done|error|collection cancelled)" "$OUT/logcat.txt")   # a tag may be used again: wait for a new end line
  A shell am start -n dev.moeflash.demo.chat/.ChatActivity --es prompt_b64 "$(base64 < "$f" | tr -d '\n')" \
    --ez raw true --ei max_tokens "$n" --ef temperature 0 --es tag "$tag" --ez reset true "$@" > /dev/null
  for _ in $(seq 1 600); do
    [ "$(grep -acE "\[$tag\] (done|error|collection cancelled)" "$OUT/logcat.txt")" -gt "$n0" ] && break
    sleep 1
  done
  # a client cancel ends the demo-chat side at once: wait for the service's own end line of the job (max 60 s)
  local jid; jid=$(grep -aoE "\[$tag\] job [0-9]+ started" "$OUT/logcat.txt" | tail -1 | awk '{print $3}')
  for _ in $(seq 1 60); do grep -aqE "MoeEngine.*job ${jid:-x} (done|failed)" "$OUT/logcat.txt" && break; sleep 1; done
  sleep 1
  kill "$zp" 2>/dev/null
  zone_check "$tag"
  grep -aE "\[$tag\]|prompt:|moe-hybrid:|job [0-9]+ (done|failed|cancel)" "$OUT/logcat.txt" | grep -av answer_b64 | tail -8
  A shell pidof $PKG > /dev/null || echo "$tag: WARNING the engine service process is gone"
}

reload() {   # unload, gates, load; waits for the load line
  A shell am start -n $PKG/.MainActivity --es action unload > /dev/null; sleep 3
  gates
  local n0; n0=$(grep -acE "MoeEngine.*(model loaded|fail)" "$OUT/logcat.txt")
  A shell am start -n $PKG/.MainActivity --es action load > /dev/null
  for _ in $(seq 1 180); do [ "$(grep -acE "MoeEngine.*(model loaded|fail)" "$OUT/logcat.txt")" -gt "$n0" ] && break; sleep 1; done
  grep -aE "GPU prompt reading|model loaded|fail" "$OUT/logcat.txt" | tail -3
}

case "${1:-}" in
  check)
    echo "local: engine-service $(unzip -p "$APK_E" lib/arm64-v8a/libmoeflash_jni.so | md5 -q) (libmoeflash_jni.so in the APK), demo-chat $(md5 -q "$APK_C")"
    A shell "ls -l $MODEL $STAGE; grep -i opencl /vendor/etc/public.libraries.txt; ls -l /vendor/lib64/libOpenCL.so; dumpsys battery | grep temperature; grep MemAvailable /proc/meminfo; pidof $PKG dev.moeflash.demo.chat || echo 'apps not running'"
    A shell dumpsys package $PKG | grep -aE "versionCode|lastUpdateTime|usesOptionalNativeLibraries|libOpenCL" || echo "$PKG not installed";;
  install)
    A install -r "$APK_E" && A install -r "$APK_C"
    A shell dumpsys package $PKG | grep -iE "lastUpdateTime|libOpenCL";;
  setup)
    A shell wm dismiss-keyguard
    A logcat -c
    kill "$(cat "$OUT/logcat.pid" 2>/dev/null)" 2>/dev/null   # a capture of an earlier setup
    adb -s "$S" logcat -v time -s 'MoeEngine:*' 'MoeDemo:*' 'moeflash-jni:*' 'moeflash-native:*' 'llama:*' 'AndroidRuntime:E' > "$OUT/logcat.txt" 2>&1 &
    echo $! > "$OUT/logcat.pid"
    A shell am start -n $PKG/.MainActivity --es action set --es gpu_prompt auto --ei k 6 --es model_path "$MODEL" --es stage_path "''" > /dev/null
    sleep 2
    gates
    A shell am start -n $PKG/.MainActivity --es action load > /dev/null
    for _ in $(seq 1 120); do grep -aqE "MoeEngine.*(model loaded|fail)" "$OUT/logcat.txt" && break; sleep 1; done
    grep -aE "OpenCL|GPU prompt reading|model loaded|fail|ggml_opencl" "$OUT/logcat.txt" | tail -8;;
  long)  chat svc-app-long bench/prompts/long-research-q.txt 64;;
  short) chat svc-app-short bench/prompts/prose-turn.txt 64;;
  trim)
    A shell am send-trim-memory $PKG RUNNING_LOW; sleep 2
    grep -aE "onTrimMemory" "$OUT/logcat.txt" | tail -2;;
  off)
    A shell am start -n $PKG/.MainActivity --es action set --es gpu_prompt off > /dev/null
    reload
    chat svc-app-long-off bench/prompts/long-research-q.txt 64;;
  defaults)   # the service defaults (GPU Auto, k 8, the plain GGUF found by the app) with the GPU path, then GPU Off
    A shell am start -n $PKG/.MainActivity --es action set --es gpu_prompt auto --ei k 8 --es model_path "''" --es stage_path "''" > /dev/null
    reload
    chat svc-app-long-k8 bench/prompts/long-research-q.txt 64;;
  defaults-off)   # the same with GPU prompt Off (CPU reference at the defaults), then Auto again
    A shell am start -n $PKG/.MainActivity --es action set --es gpu_prompt off --ei k 8 --es model_path "''" --es stage_path "''" > /dev/null
    reload
    chat svc-app-long-k8-off bench/prompts/long-research-q.txt 64
    A shell am start -n $PKG/.MainActivity --es action set --es gpu_prompt auto > /dev/null;;
  b2b)   # 3 long prompts in a row, as demo-chat sends them (raw: no prompt cache; 3 different prompts), no cool-down
         # beyond the gates (battery <= 38.0 C)
         # (the first one starts with the GPU zone <= COOL_GPU_C, default 42 C; the next two do not wait for it)
    COOL_GPU_C=${COOL_GPU_C:-42} chat svc-app-b2b1 bench/prompts/long-research-q.txt 64
    COOL_GPU_C= chat svc-app-b2b2 bench/prompts/sk3-ferry-q.txt 64
    COOL_GPU_C= chat svc-app-b2b3 bench/prompts/long-research-q2.txt 64;;
  cancel)   # cancel from the client CANCEL_MS after submitting (default 15 s: model G ~4-5 s + ~10 s of the GPU read),
            # then the same prompt again (must work and give the uncancelled answer)
    chat svc-app-cancel bench/prompts/long-research-q.txt 64 --ei cancel_after_ms "${CANCEL_MS:-15000}"
    chat svc-app-after-cancel bench/prompts/long-research-q.txt 64;;
  warm)   # heat stop in the app: a k 8 GPU job (cool start, COOL_GPU_C default 42), then the same long prompt as soon as
          # the GPU zone first reads <= 50 C (>= 44 C; 1 s poll). TRY=N names the tags (svc-app-heat<N>, svc-app-warm<N>)
    COOL_GPU_C=${COOL_GPU_C:-42} chat "svc-app-heat${TRY:-1}" bench/prompts/long-research-q.txt 64
    ( COOL_GPU_C= WARM_HI_C=${WARM_HI_C:-50} WARM_LO_C=${WARM_LO_C:-44} chat "svc-app-warm${TRY:-1}" bench/prompts/long-research-q.txt 64 );;
  restore)
    A shell am start -n $PKG/.MainActivity --es action set --es gpu_prompt auto --ei k 8 --es model_path "''" --es stage_path "''" > /dev/null
    A shell am start -n $PKG/.MainActivity --es action unload > /dev/null
    kill "$(cat "$OUT/logcat.pid" 2>/dev/null)" 2>/dev/null; echo "logcat capture stopped: $OUT/logcat.txt";;
  report)
    L="$OUT/logcat.txt"
    chk() { if grep -aqE "$2" "$L"; then echo "found    $1"; else echo "MISSING  $1"; fi; }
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
    grep -anE "GPU zone unknown|GPU prompt path failed|not available|heat stop yes|stopped \(|FATAL|AndroidRuntime|memory guard|code -[0-9]" "$L" \
      | grep -avE "not available: off|stopped \(cancel\)" | head -20;;
  *) sed -n 2,28p "$0"; exit 1;;
esac
