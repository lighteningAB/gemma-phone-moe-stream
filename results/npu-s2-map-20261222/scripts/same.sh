#!/bin/bash
# same.sh BUILD : the same amount taken from both builds. Engine loaded, idle in the background (adj 200); another app takes exactly 5, 6 or 7 GiB in one
# go and holds it 6 s, twice each. What is left of the engine: model still loaded / the app's own guard unloaded it / Android killed the process.
[ $# -ge 1 ] || { echo "BUILD needed"; exit 2; }; source "$(dirname "$0")/app.sh"; B=$1; N=same/$B; mkdir -p "$R/logs/same"; exec > >(tee "$R/logs/$N.txt") 2>&1
[ "$(adb shell 'sha256sum $(pm path dev.moeflash.engine | sed s/package://)' | cut -c1-12)" = "$(shasum -a 256 $APKS/$B.apk | cut -c1-12)" ] || install $B
startlog $N; guard; engine --es action set --es dense_device auto
for T in 5-1 6-1 7-1 5-2 6-2 7-2; do adb shell "$D/mapkit pc $M read" > /dev/null; cool 40000; unload; load load-$T > /dev/null
  adb shell am start -a android.settings.SETTINGS > /dev/null; sleep 2; adb shell am start -n $CHAT > /dev/null; sleep 2; adb shell input keyevent KEYCODE_HOME; sleep 7
  P=$(adb shell pidof dev.moeflash.engine); A0=$(adb shell cat /proc/$P/oom_score_adj); adb logcat -b main -c; mark "begin take-$T"
  O=$(adb shell "$D/mapkit ramp 256 0 $((${T%-*}*1024)) 0 6" | tee -a "$R/logs/$N.ramps" | grep RESULT); sleep 2; mark "end take-$T"
  if [ "$P" != "$(adb shell pidof dev.moeflash.engine)" ]; then S="ANDROID KILLED THE ENGINE"; elif adb logcat -d -s 'MoeEngine:*' | grep -q 'unloaded (memory guard)'; then S="guard unloaded the model"; else S="model still loaded"; fi
  echo "$B take ${T%-*} GiB run ${T#*-} (adj before $A0): $S | $O"; done
unguard $N; stoplog $N
