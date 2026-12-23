#!/bin/bash
# mem.sh BUILD REP : no filler. First load with the check, a later load, ~2,000-token prompt + 160-token reply, engine kill priority
[ $# -ge 2 ] || { echo "BUILD and REP needed"; exit 2; }; source "$(dirname "$0")/app.sh"; B=$1; N=mem/$B-r$2; mkdir -p "$R/logs/mem"; exec > >(tee "$R/logs/$N.txt") 2>&1
install $B; engine --es npu_check clear; sleep 3; adb shell "$D/mapkit pc $M read"; cool; startlog $N; guard; sleep 5
engine --es action set --es dense_device auto; load load-check; adj "engine screen in front, model loaded"; smaps
unload; load load-again; smaps
chat reply $R/prompts/p2000.txt 160; sleep 6; adj "chat app in front, job running"; chatwait reply
adj "chat app in front, idle"; adb shell am start -a android.settings.SETTINGS > /dev/null; sleep 4; adj "another app (Settings) in front, model loaded, idle"
adb shell input keyevent KEYCODE_HOME; sleep 4; adj "home screen, idle"; sleep 1
unguard $N; stoplog $N
