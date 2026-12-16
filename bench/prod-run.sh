#!/usr/bin/env bash
# Hybrid session validation: one phone job of bench/configs/gpu-moe-session.json per id (gates as bench/hyb-run.sh: battery <= 38.0 C, MemAvailable >= 6 GB, no other job).
# CONFIG=<json> (default bench/configs/gpu-moe-session.json). NOWAIT=1: no battery wait (heat series). Stop rule: refuses to start once two runs of this series passed 105 C on the GPU zone (build/prod-phone-logs/gpu-hot.count).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
S="${SERIAL:-${ANDROID_SERIAL:?set SERIAL or ANDROID_SERIAL}}"; LOG=build/prod-phone-logs; mkdir -p "$LOG"; ST=results/gpu-moe-session-starts.tsv
CFG="${CONFIG:-bench/configs/gpu-moe-session.json}"; NAME=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['name'])" "$CFG")
for ID in "$@"; do
  HOT=$(cat "$LOG/gpu-hot.count" 2>/dev/null || echo 0)
  if [ "$HOT" -ge 2 ]; then echo "$ID: GPU zone passed 105 C twice, series stopped" | tee -a "$ST"; exit 4; fi
  while :; do
    T=$(adb -s "$S" shell dumpsys battery | awk '/temperature/{print $2}')
    [ "${T:-999}" -le 380 ] && break
    [ "${NOWAIT:-0}" = 1 ] && break   # back-to-back heat series: only bench/run.py's own cool-down (the 105 C stop rule still applies)
    sleep 20
  done
  MEM=$(adb -s "$S" shell cat /proc/meminfo | awk '/MemAvailable/{print $2}')
  APP=$(adb -s "$S" shell pidof dev.moeflash.engine | tr -d '\r\n')
  if [ "$MEM" -lt 6000000 ]; then echo "$ID: MemAvailable $MEM kB < 6000000, not started" | tee -a "$ST"; exit 2; fi
  if pgrep -f 'gemma-4-26B|gemma-4-26b' > /dev/null; then echo "$ID: a 26B process runs on the Mac, not started" | tee -a "$ST"; exit 3; fi
  if adb -s "$S" shell pidof llama-completion llama-cli llama-bench llama-moe-hybrid llama-moe-session moe-gpupack moeflash-core-test | grep -q .; then echo "$ID: another job runs, not started" | tee -a "$ST"; exit 3; fi
  printf '%s\t%s\tbatt_start=%s\tmemavail_kb=%s\tengine_app_pid=%s\n' "$(date +%H:%M:%S)" "$ID" "$T" "$MEM" "${APP:-none}" >> "$ST"
  python3 bench/run.py --serial "$S" --config "$CFG" --only "$ID" > "$LOG/$ID.log" 2>&1
  MF="$LOG/mem-$ID-$(date +%H%M%S).tsv"
  adb -s "$S" pull "/data/local/tmp/gemma/bench/out/mem-$ID.tsv" "$MF" > /dev/null 2>&1 && adb -s "$S" shell rm -f "/data/local/tmp/gemma/bench/out/mem-$ID.tsv"
  adb -s "$S" pull "/data/local/tmp/gemma/bench/out/vm-$ID.tsv" "$LOG/vm-$ID-${MF##*-}" > /dev/null 2>&1 && adb -s "$S" shell rm -f "/data/local/tmp/gemma/bench/out/vm-$ID.tsv"   # optional /proc/vmstat trace (gate 5 ids)
  adb -s "$S" pull "/data/local/tmp/gemma/bench/out/zt-$ID.tsv" "$LOG/zt-$ID-${MF##*-}" > /dev/null 2>&1 && adb -s "$S" shell rm -f "/data/local/tmp/gemma/bench/out/zt-$ID.tsv"   # optional fast zone trace (gate 6 ids)
  MINMEM=$(awk 'NF==2 && (m=="" || $2<m){m=$2} END{print m}' "$MF" 2>/dev/null)
  T2=$(adb -s "$S" shell dumpsys battery | awk '/temperature/{print $2}')
  D=$(ls -d results/"$NAME"-2* | tail -1)
  GT=$(python3 -c "import csv,sys; r=list(csv.DictReader(open('$D/runs.csv')))[-1]; print(r['t_gpu_max_max'], r['throttled'])")
  case "$GT" in 10[5-9].*|1[1-9][0-9].*) [ "$(python3 -c "print(int(float('${GT%% *}')>105.0))")" = 1 ] && echo $((HOT+1)) > "$LOG/gpu-hot.count";; esac
  printf '%s\t%s\tbatt_end=%s\tmemavail_min_kb=%s\tgpu_zone_max=%s\tthrottled=%s\tdir=%s\t%s\n' "$(date +%H:%M:%S)" "$ID" "$T2" "${MINMEM:-?}" "${GT%% *}" "${GT##* }" "$D" "$(grep -E 'prompt eval time|^ +decode|abort=' "$LOG/$ID.log" | tr -s ' ')" >> "$ST"
done
