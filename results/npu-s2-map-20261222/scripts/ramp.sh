#!/bin/bash
# ramp.sh BUILD REP... : how much can another app take before Android kills the engine? 256 MiB every 400 ms (0.6 GB/s). Per REP: (a) engine idle behind the
# home screen, model loaded; (b) a 256-token reply running in the chat app in front. Same start for both builds: file in the page cache, model freshly loaded.
[ $# -ge 2 ] || { echo "BUILD and REP needed"; exit 2; }; source "$(dirname "$0")/app.sh"; B=$1; shift; mkdir -p "$R/logs/ramp"
for K in "$@"; do N=ramp/$B-r$K; { [ "$(adb shell 'sha256sum $(pm path dev.moeflash.engine | sed s/package://)' | cut -c1-12)" = "$(shasum -a 256 $APKS/$B.apk | cut -c1-12)" ] || install $B
startlog $N; guard; engine --es action set --es dense_device auto
for W in idle reply; do adb shell "$D/mapkit pc $M read" > /dev/null; cool 38000; unload; load load-$W; mark "begin ramp-$W"
  if [ $W = idle ]; then adb shell input keyevent KEYCODE_HOME; sleep 3; else chat reply $R/prompts/p600.txt 256; waitlog 'first token' 60; fi; adj "ramp $W"
  adb shell "$D/mapkit ramp 256 400 11000"; mark "end ramp-$W"; [ $W = reply ] && { waitlog "\[reply\] (token_ms|error)" 60; adb logcat -d -s 'MoeEngine:*' 'MoeDemo:*' | grep -E 'job [0-9]+ (done|failed)|\] error|token_ms' | cut -d: -f4- | cut -c1-300; mark "end reply"; }; done
unguard $N; stoplog $N; } 2>&1 | tee "$R/logs/$N.txt"; done
