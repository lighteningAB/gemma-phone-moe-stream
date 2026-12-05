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
# Watchdog: make the workload the kernel's first choice to kill, and kill it
# ourselves on a deadline or when free memory stays low (a thrashing phone
# stops answering adb, so the host cannot be relied on to do this).
echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
WD_TIMEOUT=${WD_TIMEOUT:-600}; WD_MIN_AVAIL_KB=${WD_MIN_AVAIL_KB:-800000}; WD_LOW_N=${WD_LOW_N:-4}
ABORT=; LOW=0
{
  printf 't_up'
  for p in 0 2 5 7; do printf '\tfcur%s\tfmax%s' $p $p; done
  printf '\thwm_kb\trssanon_kb\trssfile_kb\tcur_ua\tout_b'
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
  ob=$(wc -c < "$OUT/stdout.txt")
  L="$L	$hwm	$an	$fl	$c	$ob"
  while read -r _ p; do read -r t < $p; L="$L	$t"; done < $Z
  echo "$L" >> "$OUT/samples.tsv"
  if [ "${WD_TASKS:-0}" = 1 ]; then  # per thread: uptime tid utime stime last_cpu (comm must have no spaces)
    for t in /proc/$PID/task/*; do
      read -r a _ _ _ _ _ _ _ _ _ _ _ _ ut st _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ cpu _ < $t/stat 2>/dev/null && echo "$up	$a	$ut	$st	$cpu"
    done >> "$OUT/tasks.tsv"
  fi
  N=$((N+1))
  while read -r k v _; do [ "$k" = MemAvailable: ] && break; done < /proc/meminfo
  if [ "$v" -lt "$WD_MIN_AVAIL_KB" ]; then LOW=$((LOW+1)); else LOW=0; fi
  [ $LOW -ge $WD_LOW_N ] && ABORT=low_memory
  [ "${up%.*}" -ge $(( ${up0%.*} + WD_TIMEOUT )) ] && ABORT=timeout
  if [ -n "$ABORT" ]; then kill -9 $PID; break; fi
  sleep $IV
done
wait $PID; RC=$?
read -r up1 _ < /proc/uptime
# own CPU ticks (utime stime cutime cstime of this shell; cu* includes the reaped workload, so only use when workload is idle)
read -r _ _ _ _ _ _ _ _ _ _ _ _ _ ut st cut cst _ < /proc/$$/stat
echo "rc=$RC pid=$PID up_start=$up0 up_end=$up1 samples=$N sh_ticks=$((ut+st)) child_ticks=$((cut+cst)) abort=${ABORT:-none}" > "$OUT/meta.txt"
