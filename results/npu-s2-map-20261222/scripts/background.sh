#!/bin/bash
# background.sh BUILD : the engine at its weakest (model loaded, idle, two other apps used since: adj 200) while another app grows, until the engine dies or
# MemAvailable is 1100 MB. burst = 256 MiB steps without a pause (about 3 GB/s), slow = every 400 ms (0.6 GB/s)
[ $# -ge 1 ] || { echo "BUILD needed"; exit 2; }; source "$(dirname "$0")/app.sh"; B=$1; N=background/$B; mkdir -p "$R/logs/background"; exec > >(tee "$R/logs/$N.txt") 2>&1
[ "$(adb shell 'sha256sum $(pm path dev.moeflash.engine | sed s/package://)' | cut -c1-12)" = "$(shasum -a 256 $APKS/$B.apk | cut -c1-12)" ] || install $B
startlog $N; guard; engine --es action set --es dense_device auto
for T in burst-1 slow-1 burst-2 slow-2 burst-3; do adb shell "$D/mapkit pc $M read" > /dev/null; cool 40000; unload; load load-$T | cut -c1-40
  adb shell am start -a android.settings.SETTINGS > /dev/null; sleep 2; adb shell am start -n $CHAT > /dev/null; sleep 2; adb shell input keyevent KEYCODE_HOME
  for i in 1 2 3 4 5 6 7 8 9 10; do [ "$(adb shell 'cat /proc/$(pidof dev.moeflash.engine)/oom_score_adj')" = 200 ] && break; sleep 1; done; adj "$T"
  I=400; [ ${T%-*} = burst ] && I=0; mark "begin $T"; adb shell "$D/mapkit ramp 256 $I 11000" | tee -a "$R/logs/$N.ramps" | grep RESULT; mark "end $T"; sleep 4; done
unguard $N; stoplog $N
