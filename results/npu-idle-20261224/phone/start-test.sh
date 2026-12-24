#!/system/bin/sh
# start-test.sh [battery-run test options] : cable-in smoke test (~2 min with --rounds 1).
# Everything written says TEST; collect.py refuses its power numbers.
cd /data/local/tmp/gemma/npu-idle || exit 1
input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; sleep 1
. ./run.conf
M=$(echo $MODES | tr ' ' ,); case "$*" in *--modes*) M= ;; esac
R=1; case "$*" in *--rounds*) R= ;; esac
exec ./battery-run --dir /data/local/tmp/gemma/npu-idle --idle-wake --test ${M:+--modes $M} ${R:+--rounds $R} "$@"
