# runs ON the phone: sampler.sh OUTFILE  -- once a second: time, MemAvailable, SwapFree, VmRSS/VmHWM of the engine app and the filler, LMK-relevant pids alive
OUT=$1
while true; do
  ma=$(awk '/MemAvailable/{print $2}' /proc/meminfo); sf=$(awk '/SwapFree/{print $2}' /proc/meminfo)
  e=$(pidof dev.moeflash.engine); f=$(pidof memfill); d=$(pidof dev.moeflash.demo.chat)
  er=$( [ -n "$e" ] && awk '/VmRSS|VmHWM/{printf "%s%s ",$1,$2}' /proc/$e/status ); fr=$( [ -n "$f" ] && awk '/VmRSS/{printf "%s%s",$1,$2}' /proc/$f/status )
  echo "$(date +%H:%M:%S) memavail_kB=$ma swapfree_kB=$sf engine_pid=${e:-DEAD} [$er] memfill_pid=${f:-DEAD} [$fr] chat_pid=${d:-none}" >> $OUT
  sleep 1
done
