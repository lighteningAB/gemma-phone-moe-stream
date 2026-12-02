#!/system/bin/sh
# On-device runner + sampler (one long-lived shell, no adb call per sample).
# usage: device_run.sh OUTDIR INTERVAL_S CURRENT(0|1) WORKDIR CMD...
# Reads zone list from /data/local/tmp/gemma/bench/zones ("name path" per line).
OUT=$1; IV=$2; CUR=$3; WD=$4; shift 4
Z=/data/local/tmp/gemma/bench/zones
CPU=/sys/devices/system/cpu/cpufreq
mkdir -p "$OUT"; cd "$WD" || exit 99
export LD_LIBRARY_PATH=.
read -r up0 _ < /proc/uptime
( exec "$@" ) > "$OUT/stdout.txt" 2> "$OUT/stderr.txt" < /dev/null &
PID=$!
{
  printf 't_up'
  for p in 0 2 5 7; do printf '\tfcur%s\tfmax%s' $p $p; done
  printf '\thwm_kb\trssanon_kb\trssfile_kb\tcur_ua'
  while read -r n _; do printf '\t%s' "$n"; done < $Z
  echo
} > "$OUT/samples.tsv"
N=0
while [ -d /proc/$PID ]; do
  read -r up _ < /proc/uptime
  L=$up
  for p in 0 2 5 7; do
    read -r a < $CPU/policy$p/scaling_cur_freq; read -r b < $CPU/policy$p/scaling_max_freq
    L="$L	$a	$b"
  done
  hwm=; an=; fl=
  while read -r k v _; do
    case $k in VmHWM:) hwm=$v;; RssAnon:) an=$v;; RssFile:) fl=$v; break;; esac
  done < /proc/$PID/status 2>/dev/null
  c=; [ "$CUR" = 1 ] && c=$(cmd battery get -f current_now)
  L="$L	$hwm	$an	$fl	$c"
  while read -r _ p; do read -r t < $p; L="$L	$t"; done < $Z
  echo "$L" >> "$OUT/samples.tsv"
  N=$((N+1))
  sleep $IV
done
wait $PID; RC=$?
read -r up1 _ < /proc/uptime
# own CPU ticks (utime stime cutime cstime of this shell; cu* includes the reaped workload, so only use when workload is idle)
read -r _ _ _ _ _ _ _ _ _ _ _ _ _ ut st cut cst _ < /proc/$$/stat
echo "rc=$RC pid=$PID up_start=$up0 up_end=$up1 samples=$N sh_ticks=$((ut+st)) child_ticks=$((cut+cst))" > "$OUT/meta.txt"
