#!/system/bin/sh
# start.sh : the REAL NPU idle-power test. Takes no options on purpose. Cable in, phone unlocked.
cd /data/local/tmp/gemma/npu-idle || exit 1
[ $# = 0 ] || { echo "start.sh takes no options. For a cable-in smoke test use start-test.sh"; exit 2; }
input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; sleep 1
. ./run.conf
for p in $(ps -A -o RSS,NAME | awk '$1 > 1000000 && $2 ~ /^dev\.moeflash\./ {print $2}'); do echo "stopping $p"; am force-stop "${p%%:*}"; done
exec ./battery-run --dir /data/local/tmp/gemma/npu-idle --idle-wake --modes "$(echo $MODES | tr ' ' ,)" ${ROUNDS:+--rounds $ROUNDS}
