#!/bin/bash
# squeeze.sh BUILD REP FLOOR_MIB SECONDS [PROMPT] : model already loaded and checked. A second process takes memory until MemAvailable is FLOOR_MIB and
# holds it SECONDS while the 256-token reply runs, so Android must drop file pages. PROMPT=1: squeeze during the 2,000-token prompt instead.
[ $# -ge 2 ] || { echo "BUILD and REP needed"; exit 2; }; source "$(dirname "$0")/app.sh"; B=$1; N=squeeze/$B-f$3-s$4${5:+-prompt}-r$2; mkdir -p "$R/logs/squeeze"; exec > >(tee "$R/logs/$N.txt") 2>&1
[ "$(adb shell 'sha256sum $(pm path dev.moeflash.engine | sed s/package://)' | cut -c1-12)" = "$(shasum -a 256 $APKS/$B.apk | cut -c1-12)" ] || install $B
cool; startlog $N; guard; engine --es action set --es dense_device auto; unload; load load
P=$R/prompts/p600.txt; [ -n "$5" ] && P=$R/prompts/p2000.txt
chat calm $P 256; chatwait calm; adb shell "$D/mapkit pc $M stat"
chat squeezed $P 256; [ -n "$5" ] && waitlog 'started' 30 || waitlog 'first token' 60
adb shell "$D/mapkit squeeze $3 $4" & SQ=$!; sleep 6; adb shell "$D/mapkit pc $M stat"; chatwait squeezed 400; wait $SQ
adb shell "$D/mapkit pc $M stat"; adj "after"; chat after $P 256; chatwait after
# the same squeeze while the engine is idle behind the home screen (its weakest moment, adj 200), then one more reply
adb shell input keyevent KEYCODE_HOME; sleep 3; adj "home, idle, before the squeeze"; mark "begin idle-squeeze"; adb shell "$D/mapkit squeeze $3 10"; mark "end idle-squeeze"
echo "engine alive: $(adb shell pidof dev.moeflash.engine)"; chat after-idle $P 64; chatwait after-idle
unguard $N; stoplog $N
