#!/system/bin/sh
# start-test.sh [battery-run test options] : cable-in dry run. Everything it writes says TEST; collect.py refuses its energy numbers.
# While it runs, the file TEST-inject (lines: temp=45000, mem=400000, level=29, power=in|out, hang=1, stuck=1,
# bad_battery=N, bad_temp=N: the next N readings get no answer) plays faults. See README.
cd /data/local/tmp/gemma/npu-battery || exit 1
input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; sleep 1 # opens a lock screen without a PIN; with one, battery-run refuses
. ./run.conf
M=$(echo $MODES | tr ' ' ,); case "$*" in *--modes*) M= ;; esac
exec ./battery-run --test ${M:+--modes $M} "$@"
