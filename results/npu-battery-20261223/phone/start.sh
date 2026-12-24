#!/system/bin/sh
# start.sh : the REAL battery test. Takes no options on purpose. Cable in, phone unlocked. Returns at once; the test runs on its own.
cd /data/local/tmp/gemma/npu-battery || exit 1
[ $# = 0 ] || { echo "start.sh takes no options. For a cable-in dry run use start-test.sh"; exit 2; }
input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; sleep 1 # opens a lock screen without a PIN; with one, battery-run refuses
. ./run.conf
# a moeflash app that holds a model would take memory and power
for p in $(ps -A -o RSS,NAME | awk '$1 > 1000000 && $2 ~ /^dev\.moeflash\./ {print $2}'); do echo "stopping $p"; am force-stop "${p%%:*}"; done
exec ./battery-run --modes "$(echo $MODES | tr ' ' ,)" ${ROUNDS:+--rounds $ROUNDS}
