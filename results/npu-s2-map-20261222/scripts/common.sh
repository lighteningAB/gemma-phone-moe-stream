# helpers; source this. Phone 3 only.
export ANDROID_SERIAL=${ANDROID_SERIAL:?serial of Phone 3}
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; D=/data/local/tmp/gemma/npu-s2-map; M=/data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf
A=dev.moeflash.engine/.MainActivity; CHAT=dev.moeflash.demo.chat/.ChatActivity
btemp() { adb shell cat /sys/class/thermal/thermal_zone74/temp; }
# the phone-side guard and sampler (45.0 C and 500 MB stops): guard NAME ... unguard NAME -> logs/NAME.csv
guard() { adb shell "pkill mapkit; cd $D && (setsid ./mapkit sample out/run.csv < /dev/null > /dev/null 2>&1 &)"; sleep 1; adb shell "pidof mapkit > /dev/null" || { echo "GUARD NOT RUNNING"; exit 1; }; }
unguard() { mkdir -p "$(dirname "$R/logs/$1")"; adb shell "pkill mapkit"; adb pull $D/out/run.csv "$R/logs/$1.csv" > /dev/null; grep '^#' "$R/logs/$1.csv"; true; }
cool() { local lim=${1:-34000} t; for i in $(seq 1 400); do t=$(btemp); [ "$t" -le "$lim" ] && break; sleep 5; done; echo "start_battery=$t"; }
engine() { adb shell am start -n $A "$@" > /dev/null; }
# waitlog REGEX SECONDS: a MoeEngine or MoeDemo line since the last logcat -c
waitlog() { local i; for i in $(seq 1 $(($2*2))); do adb logcat -d -s 'MoeEngine:*' 'MoeDemo:*' | grep -qE "$1" && return 0; sleep 0.5; done; echo "TIMEOUT waiting for $1"; return 1; }
