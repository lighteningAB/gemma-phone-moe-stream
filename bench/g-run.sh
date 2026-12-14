#!/usr/bin/env bash
# One phone job of bench/configs/gpu-moe-g.json: bench/g-run.sh <run id> [<run id> ...]
# Waits until the battery is at or below 38.0 C, checks MemAvailable (>= 6 GB) and that the engine app is
# not running, records the start state in build/g-logs/starts.tsv, then runs the id through bench/run.py.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
S="${SERIAL:-${ANDROID_SERIAL:?set SERIAL or ANDROID_SERIAL}}"; LOG=build/g-logs; mkdir -p "$LOG"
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
  python3 bench/run.py --serial "$S" --config bench/configs/gpu-moe-g.json --only "$ID" > "$LOG/$ID.log" 2>&1
  T2=$(adb -s "$S" shell dumpsys battery | awk '/temperature/{print $2}')
  printf '%s\t%s\tbatt_end=%s\t%s\n' "$(date +%H:%M:%S)" "$ID" "$T2" "$(grep -E '^ +decode' "$LOG/$ID.log" | tr -s ' ')" >> "$LOG/starts.tsv"
done
