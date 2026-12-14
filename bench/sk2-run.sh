#!/usr/bin/env bash
# Gate 2 skeptic review: one phone job of bench/configs/gpu-moe-skeptic2.json per id (same gates as bench/g2-run.sh).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
S="${SERIAL:-${ANDROID_SERIAL:?set SERIAL or ANDROID_SERIAL}}"; LOG=build/sk2-logs; mkdir -p "$LOG"
for ID in "$@"; do
  while :; do
    T=$(adb -s "$S" shell dumpsys battery | awk '/temperature/{print $2}')
    [ "${T:-999}" -le 380 ] && break
    sleep 20
  done
  MEM=$(adb -s "$S" shell cat /proc/meminfo | awk '/MemAvailable/{print $2}')
  APP=$(adb -s "$S" shell pidof dev.moeflash.engine | tr -d '\r\n')
  if [ "$MEM" -lt 6000000 ]; then echo "$ID: MemAvailable $MEM kB < 6000000, not started" | tee -a "$LOG/starts.tsv"; exit 2; fi
  if adb -s "$S" shell pidof llama-completion llama-cli llama-bench | grep -q .; then echo "$ID: another job runs, not started" | tee -a "$LOG/starts.tsv"; exit 3; fi
  printf '%s\t%s\tbatt_start=%s\tmemavail_kb=%s\tengine_app_pid=%s\n' "$(date +%H:%M:%S)" "$ID" "$T" "$MEM" "${APP:-none}" >> "$LOG/starts.tsv"
  python3 bench/run.py --serial "$S" --config bench/configs/gpu-moe-skeptic2.json --only "$ID" > "$LOG/$ID.log" 2>&1
  MF="$LOG/mem-$ID-$(date +%H%M%S).tsv"
  adb -s "$S" pull "/data/local/tmp/gemma/bench/out/mem-$ID.tsv" "$MF" > /dev/null 2>&1 && adb -s "$S" shell rm -f "/data/local/tmp/gemma/bench/out/mem-$ID.tsv"
  MINMEM=$(awk 'NF==2 && (m=="" || $2<m){m=$2} END{print m}' "$MF" 2>/dev/null)
  T2=$(adb -s "$S" shell dumpsys battery | awk '/temperature/{print $2}')
  printf '%s\t%s\tbatt_end=%s\tmemavail_min_kb=%s\t%s\n' "$(date +%H:%M:%S)" "$ID" "$T2" "${MINMEM:-?}" "$(grep -E 'prompt eval time|^ +decode' "$LOG/$ID.log" | tr -s ' ')" >> "$LOG/starts.tsv"
done
