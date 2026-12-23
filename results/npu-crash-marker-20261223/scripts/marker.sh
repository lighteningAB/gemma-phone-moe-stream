#!/bin/bash
# marker.sh CASE : one case of plan.md on Phone 3. Needs ANDROID_SERIAL. Uses S2's phone tools (mapkit in $D, with its permission).
set -u
export ANDROID_SERIAL=${ANDROID_SERIAL:?serial of Phone 3}
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; L=$R/logs; S=$R/screens; mkdir -p $L $S
D=/data/local/tmp/gemma/npu-s2-map; M=/data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf
P=dev.moeflash.engine; A=$P/.MainActivity; CHAT=dev.moeflash.demo.chat/.ChatActivity
PROMPT="Explain in a few short paragraphs why the sky is blue and why sunsets are red."
engine() { adb shell am start -n $A "$@" > /dev/null; }
pid() { adb shell pidof $P | tr -d '\r'; }
mark() { adb shell log -t MARKERTEST "$*"; echo "== $*"; }
waitlog() { local i; for i in $(seq 1 $(($2*2))); do adb logcat -d -s 'MoeEngine:*' 'MoeDemo:*' | grep -qE "$1" && return 0; sleep 0.5; done; echo "TIMEOUT waiting for $1"; return 1; }
waitdead() { local i; for i in $(seq 1 60); do [ -z "$(pid)" ] && return 0; sleep 0.5; done; echo "STILL ALIVE"; return 1; }
guard() { adb shell "pkill mapkit; cd $D && (setsid ./mapkit sample out/marker.csv < /dev/null > /dev/null 2>&1 &)"; sleep 1; adb shell "pidof mapkit > /dev/null" || { echo "GUARD NOT RUNNING"; exit 1; }; }
unguard() { adb shell "pkill mapkit"; adb pull $D/out/marker.csv "$L/$1.csv" > /dev/null; grep '^#' "$L/$1.csv"; true; }
# the exit records of the engine only: pid, reason, status, time, description
exitinfo() { adb shell dumpsys activity exit-info $P | grep -E 'ApplicationExitInfo #|timestamp=|pid=|reason=|status=|description=' | sed -E 's/^ +//' | grep -vE 'importance|pss|rss' | head -${1:-12}; }
chat() { adb shell am start -n $CHAT --es prompt_b64 "$(printf %s "$PROMPT" | base64 | tr -d '\n')" --ez raw false --ez reset true --ei max_tokens ${2:-200} --ef temperature 0 --es tag $1 > /dev/null; }
shot() { adb exec-out screencap -p > "$S/$1.png"; }
status() { adb logcat -c; engine --es action status; waitlog 'status:' 10; adb logcat -d -s 'MoeEngine:*' | grep 'status:' | tail -1 | sed 's/.*status: //'; }
front() { engine; sleep 2; }
log() { adb logcat -d -s 'MoeEngine:*' 'MoeDemo:*' 'MARKERTEST:*' | grep -vE 'is a normal token|control-looking'; }
restart() { mark "restart"; adb logcat -c; front; waitlog 'neural chip: DSP' 20; sleep 1; log | grep -E 'NPU crash marker|neural chip' ; }
load() { adb logcat -c; engine --es action load; waitlog 'model loaded in|control failed|memory guard' 90; log | grep -E 'model loaded|NPU check (PASS|FAIL)|control failed|NPU crash' | cut -c1-400; }
rerun() { adb logcat -c; engine --es npu_check rerun; waitlog 'model loaded in|NPU check results cleared' 90; sleep 2; log | grep -E 'NPU check (PASS|FAIL)|model loaded|results cleared' | cut -c1-300; }
c=$1; exec > >(tee "$L/$c.txt") 2>&1
echo "case $c $(date -u +%FT%TZ) apk=$(adb shell 'sha256sum $(pm path dev.moeflash.engine | sed s/package://)' | cut -c1-12) battery=$(adb shell cat /sys/class/thermal/thermal_zone74/temp)"
adb shell input keyevent KEYCODE_WAKEUP
case $c in
setup) engine --es action set --es dense_device auto --es model_path $M --es npu_crash_in off; sleep 1; front; rerun; load; status;;
1-reply-crash) guard; front; load; mark "crash hook: reply"; engine --es npu_crash_in reply; sleep 1; P0=$(pid); adb logcat -c; chat c1; waitdead; echo "died pid=$P0"
   sleep 2; exitinfo; unguard $c; restart; status; shot 1-npu-off-after-reply-crash; load; status; shot 1-next-load-on-cpu;;
2-rerun) guard; front; engine --es npu_crash_in off; rerun; status; shot 2-rerun-npu-back; adb logcat -c; chat c2 64; waitlog '\[c2\] token_ms=|job [0-9]+ done' 90; log | grep -E 'job [0-9]+ (done|failed)' | cut -c1-300; unguard $c;;
3-reply-kill9) guard; front; load; P0=$(pid); adb logcat -c; chat c3 400; waitlog '\[c3\] first token|onToken|job [0-9]+ start' 60; sleep 3; mark "kill -9 $P0"; adb shell run-as $P kill -9 $P0; waitdead; sleep 2; exitinfo
   unguard $c; restart; load; status; shot 3-after-kill9-still-npu;;
4-reply-lmk) for t in 1 2 3; do guard; front; load; P0=$(pid); adb logcat -c; chat c4$t 400; waitlog 'job [0-9]+ start' 60; sleep 3; adb shell "input keyevent KEYCODE_HOME"; sleep 1; mark "burst try $t"; adb shell "$D/mapkit burstp 8192 1000 10 2 | tail -3"; sleep 3
   unguard $c-$t; if [ -z "$(pid)" ] || [ "$(pid)" != "$P0" ]; then echo "engine pid $P0 gone"; exitinfo; restart; load; status; shot 4-after-lmk-still-npu; break; else echo "engine survived try $t"; fi; sleep 20; done;;
5-check-stops) for t in 1 2; do guard; front; engine --el npu_check_delay_ms 20000; adb logcat -c; engine --es npu_check rerun; waitlog 'crash marker saved' 60; P0=$(pid); mark "kill -9 $P0 in the check, $t"; adb shell run-as $P kill -9 $P0; waitdead; sleep 2; exitinfo 6; unguard $c-$t; restart; done
   status; shot 5-off-after-two-stops-in-check; engine --el npu_check_delay_ms 0; rerun;;
6-load-crash) guard; front; load; engine --es action unload; sleep 3; engine --es npu_crash_in load; sleep 1; P0=$(pid); adb logcat -c; engine --es action load; waitdead; sleep 2; exitinfo 6; unguard $c; restart; status; engine --es npu_crash_in off; rerun;;
7-unload-crash) guard; front; load; engine --es npu_crash_in unload; sleep 1; adb logcat -c; engine --es action unload; waitdead; sleep 2; exitinfo 6; unguard $c; restart; status; engine --es npu_crash_in off; rerun;;
8-rotation) adb shell settings put system accelerometer_rotation 0; adb shell settings put system user_rotation 0; adb shell am force-stop $P; sleep 2; adb logcat -c
   adb shell am start -n $A --es npu_check rerun > /dev/null; waitlog 'model loaded in|NPU check results cleared' 90; sleep 3
   for r in 1 0 1 0; do adb shell settings put system user_rotation $r; sleep 4; done; sleep 3; echo "checks started: $(log | grep -c 'crash marker saved')  results cleared: $(log | grep -c 'NPU check results cleared')"; log | grep -E 'NPU check|results cleared' | cut -c1-200;;
9-button) front; adb shell uiautomator dump /sdcard/ui.xml > /dev/null; U=$(mktemp); adb pull /sdcard/ui.xml $U > /dev/null; XY=$(python3 -I $R/scripts/ui-find.py $U 'text="Neural chip: '); echo "button at $XY"
   for i in 1 2 3; do adb shell input tap $XY; sleep 1; done; shot 9-chip-button-text; engine --es action set --es dense_device auto;;
end) engine --es npu_crash_in off --el npu_check_delay_ms 0; engine --es action set --es dense_device auto; adb shell settings put system accelerometer_rotation 1; rerun; adb logcat -c; chat c9 64; waitlog 'job [0-9]+ done' 90; status; shot end-state;;
esac
echo "case $c done battery=$(adb shell cat /sys/class/thermal/thermal_zone74/temp)"
