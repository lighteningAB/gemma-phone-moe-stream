#!/bin/bash
# burst.sh : the fixed-amount burst tests. burst.sh all = the 16 blocks of burst-plan.md; FAST=1 burst.sh all = those of burst-fast-plan.md (1.0 s, reply at
# adj 100: a second message in the same chat); burst.sh prep = one checked load per build (not a run)
source "$(dirname "$0")/app.sh"; if [ "$FAST" = 1 ]; then BD=burst-fast PX=F; else BD=burst PX=B; fi; mkdir -p "$R/logs/$BD"; L="$R/logs/$BD"; PY="python3 $R/scripts/burst-table.py"
one() { local N=$1 B=$2 C=$3 MB=$4 LC; { echo "run $N build=$B cond=$C mib=$MB apk=$(adb shell 'sha256sum $(pm path dev.moeflash.engine | sed s/package://)' | cut -c1-12)"
  adb shell "am force-stop dev.moeflash.demo.chat; am force-stop dev.moeflash.engine; input keyevent KEYCODE_WAKEUP; input keyevent KEYCODE_HOME"; sleep 3
  local i; for i in $(seq 1 240); do read AV T <<< "$(adb shell "awk '/MemAvailable/{print \$2}' /proc/meminfo; cat /sys/class/thermal/thermal_zone74/temp" | tr '\n' ' ')"; [ $AV -ge 10000000 ] && [ $T -le 38000 ] && break; sleep 3; done
  echo "before_load memavail_kb=$AV battery_mc=$T"; adb logcat -b all -c; adb logcat -b all -v epoch > "$L/$N.logcat" & LC=$!; guard
  engine --es action set --es dense_device auto --es model_path $M; sleep 1; engine --es action load; waitlog 'model loaded in|control failed' 60
  if [ $C = idle ]; then adb shell 'am start -a android.settings.SETTINGS > /dev/null; sleep 2; input keyevent KEYCODE_HOME; sleep 2; for i in $(seq 60); do [ "$(cat /proc/$(pidof dev.moeflash.engine)/oom_score_adj 2>/dev/null)" = 200 ] && break; sleep 1; done; sleep 2'; W=:
  else if [ "$FAST" = 1 ]; then # first message; then wait until the engine's own screen has been gone for over 15 s (Android then stops ranking it as just used)
      chat w$N $R/prompts/p600.txt 16; waitlog "\[w$N\] token_ms=" 60; sleep 9; fi
    W="logcat -b main -s MoeDemo:I -e '\[r$N\] first token' -m 1 > /dev/null; sleep 3.3"; adb shell am start -n $CHAT --es prompt_b64 "$(base64 < $R/prompts/p600.txt | tr -d '\n')" --ez raw true --ez reset $([ "$FAST" = 1 ] && echo false || echo true) --ei max_tokens 256 --ef temperature 0 --es tag r$N > /dev/null; fi
  adb shell "$W; cat /proc/[0-9]*/oom_score_adj 2>/dev/null | awk '\$1>200{a++} \$1>=0&&\$1<=200{b++} END{print \"processes adj>200:\",a,\" adj 0..200:\",b}'; dumpsys window 2>/dev/null | grep mCurrentFocus | head -1; $D/mapkit $([ "$FAST" = 1 ] && echo burstp $MB 1000 10 2 || echo burst $MB 2500 10); echo burst_rc=\$?"
  sleep 5; [ $C = reply ] && waitlog "\[r$N\] token_ms=" 45; adb shell "dumpsys window 2>/dev/null | grep mCurrentFocus | head -1"; } > "$L/$N.txt" 2>&1
  adb shell "pkill mapkit"; adb pull $D/out/run.csv "$L/$N.csv" > /dev/null; kill $LC $(pgrep -f 'logcat -b all -v epoch') 2>/dev/null
  grep -aE 'MoeEngine|MoeDemo|killinfo|am_proc_died|am_kill|lowmemorykiller' "$L/$N.logcat" | sed -E 's/,depends on provider [^]]*//' > "$L/$N.log"; mkdir -p "$FULL"; gzip -f "$L/$N.logcat"; mv "$L/$N.logcat.gz" "$FULL/"; $PY --check "$L/$N" | tee -a "$L/$N.txt" "$L/progress.txt"; }
block() { local K=$1 B=$2 O=$3 c i=0 bad=(); install $B; for c in $O; do i=$((i+1)); one $PX$K-$i-$B-$c-1 $B ${c%-*} ${c#*-}; grep -q '^INVALID' "$L/$PX$K-$i-$B-$c-1.txt" && bad+=("$i:$c"); done
  for t in 2 3; do local nb=(); for x in "${bad[@]}"; do i=${x%%:*}; c=${x#*:}; one $PX$K-$i-$B-$c-$t $B ${c%-*} ${c#*-}; grep -q '^INVALID' "$L/$PX$K-$i-$B-$c-$t.txt" && nb+=("$x"); done; bad=("${nb[@]}"); done; }
FULL=${FULL:?folder for the full phone logs, outside the repo}
W1="idle-2560 idle-4096 reply-4096 reply-2560"; W2="idle-4096 reply-2560 idle-2560 reply-4096"; W3="reply-2560 reply-4096 idle-4096 idle-2560"; W4="reply-4096 idle-2560 reply-2560 idle-4096"
case $1 in
prep) for B in base new; do install $B; engine --es npu_check clear; guard; load prep-$B; adb shell pkill mapkit; done;;
smoke) for B in new base; do install $B; one ${PX}smoke-$B $B reply 64; done;; # harness check, not a run
all) n=0; for B in base new new base new base base new base new new base new base base new; do n=$((n+1)); k=$(( ((n-1)/2) % 4 + 1 )); o=W$k; block $(printf %02d $n) $B "${!o}"; done;;
esac
