#!/bin/bash
# pressure.sh BUILD REP [GIB] : S1's filler (GIB, default 4) held by another process, then first load with the check, ~2,000-token prompt, 256-token reply
[ $# -ge 2 ] || { echo "BUILD and REP needed"; exit 2; }; source "$(dirname "$0")/app.sh"; B=$1; G=${3:-4}; N=pressure/$B-${G}g-r$2; mkdir -p "$R/logs/pressure"; exec > >(tee "$R/logs/$N.txt") 2>&1
install $B; engine --es npu_check clear; sleep 3; adb shell "$D/mapkit pc $M read"; cool; startlog $N; guard; sleep 5
engine --es action set --es dense_device auto; mark "begin filler"
adb shell "cd $D && (setsid ./memfill $((G*1024)) < /dev/null > out/filler.out 2>&1 &)"; for i in $(seq 40); do adb shell "grep -q holding $D/out/filler.out" && break; sleep 1; done; sleep 5; mark "end filler"; adb shell cat $D/out/filler.out
load load-check; adb shell "$D/mapkit pc $M stat"; adj "after the load"
chat reply $R/prompts/p2000.txt 256; chatwait reply; adb shell "$D/mapkit pc $M stat"; adj "after the reply"
echo "filler alive: $(adb shell pidof memfill)"; adb shell pkill memfill; sleep 3
unguard $N; stoplog $N
