#!/system/bin/sh
# start-rehearsal.sh : a person tries out the real unplugging once (README, "Rehearsal"). Cable in, phone unlocked. Same checks and stops
# as start.sh; every file says REHEARSAL and collect.py gives no energy numbers for it.
cd /data/local/tmp/gemma/npu-battery || exit 1
[ $# = 0 ] || { echo "start-rehearsal.sh takes no options"; exit 2; }
input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; sleep 1
exec ./battery-run --rehearsal --modes split-cpu # loads both copies, uses CPU and NPU
