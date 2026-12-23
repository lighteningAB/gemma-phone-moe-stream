# shared helpers for slice D (Phone 3). source this file.
export ANDROID_SERIAL="${ANDROID_SERIAL:?set ANDROID_SERIAL to the phone adb serial}"
A=dev.moeflash.engine/.MainActivity
CHAT=dev.moeflash.demo.chat/.ChatActivity
MODEL=/data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf
# battery temperature in tenths of a degree C
btemp() { adb shell dumpsys battery | awk '/temperature/{print $2}'; }
# wait until the battery is <= 33.0 C (LIMIT in tenths), up to 40 min; prints the temperature it started at and ended at
cool() { local lim=${LIMIT:-330} t0 t; t0=$(btemp); t=$t0
  for i in $(seq 1 240); do [ "$t" -le "$lim" ] && break; sleep 10; t=$(btemp); done
  echo "battery_temp_start=$t0 battery_temp_run=$t shell_max=$(adb shell cat /sys/class/thermal/thermal_zone3/temp)"; }
am_engine() { adb shell am start -n $A "$@" > /dev/null; sleep 2; }
# wait for a MoeEngine log line matching REGEX (default timeout 240 s)
waitlog() { local re=$1 to=${2:-240}; for i in $(seq 1 $((to/2))); do adb logcat -d -s 'MoeEngine:*' | grep -qE "$re" && return 0; sleep 2; done; echo "timeout waiting for $re" >&2; return 1; }
