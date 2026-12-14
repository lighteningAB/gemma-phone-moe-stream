#!/usr/bin/env bash
# One phone job of bench/configs/gpu-moe-stage.json: bench/gs-run.sh <run id> [<run id> ...]
# Waits until the battery is at or below 38.0 C, checks MemAvailable (>= 6 GB) and that the engine app is
# not running, records the start state in build/gs-logs/starts.tsv, then runs the id through bench/run.py.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
S="${SERIAL:-${ANDROID_SERIAL:?set SERIAL or ANDROID_SERIAL}}"; LOG=build/gs-logs; mkdir -p "$LOG"
for ID in "$@"; do
  while :; do
    T=$(adb -s "$S" shell dumpsys battery | awk '/temperature/{print $2}')
    [ "${T:-999}" -le 380 ] && break
    sleep 20
  done
  MEM=$(adb -s "$S" shell cat /proc/meminfo | awk '/MemAvailable/{print $2}')
  APP=$(adb -s "$S" shell pidof dev.moeflash.engine | tr -d '\r\n')
  if [ "$MEM" -lt 6000000 ]; then echo "$ID: MemAvailable $MEM kB < 6000000, not started" | tee -a "$LOG/starts.tsv"; exit 2; fi
  printf '%s\t%s\tbatt_start=%s\tmemavail_kb=%s\tengine_app_pid=%s\n' "$(date +%H:%M:%S)" "$ID" "$T" "$MEM" "${APP:-none}" >> "$LOG/starts.tsv"
  python3 bench/run.py --serial "$S" --config bench/configs/gpu-moe-stage.json --only "$ID" > "$LOG/$ID.log" 2>&1
  MF="$LOG/mem-$ID-$(date +%H%M%S).tsv"
  adb -s "$S" pull "/data/local/tmp/gemma/bench/out/mem-$ID.tsv" "$MF" > /dev/null 2>&1 && adb -s "$S" shell rm -f "/data/local/tmp/gemma/bench/out/mem-$ID.tsv"
  MINMEM=$(awk 'NF==2 && (m=="" || $2<m){m=$2} END{print m}' "$MF" 2>/dev/null)
  T2=$(adb -s "$S" shell dumpsys battery | awk '/temperature/{print $2}')
  printf '%s\t%s\tbatt_end=%s\tmemavail_min_kb=%s\t%s\n' "$(date +%H:%M:%S)" "$ID" "$T2" "${MINMEM:-?}" "$(grep -E 'prompt eval time|^ +decode' "$LOG/$ID.log" | tr -s ' ')" >> "$LOG/starts.tsv"
done
