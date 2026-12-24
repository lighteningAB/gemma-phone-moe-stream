#!/bin/bash
# usage: speed.sh cpu|npu N   -- Load E4B with Neural chip CPU (or Auto = NPU), one untimed warm-up reply, then N cooled replies through
# the demo-chat app (the engine service): ~516-token raw prompt (bench/prompts/q-tides.txt), 256 new tokens, greedy, conversation reset.
# Logs speed/DEV-rK.log (MoeEngine lines of the job) and prints the "job done" line.
cd "$(dirname "$0")/.."; source scripts/common.sh
DEV=$1; N=$2; P=../../bench/prompts/q-tides.txt
[ $DEV = cpu ] && S=cpu || S=auto
am_engine --es action set --es dense_device $S --es model_path $MODEL
am_engine --es action unload; sleep 4
adb logcat -c; am_engine --es action load; waitlog 'model loaded in|load failed' 180; sleep 2
adb logcat -d -s 'MoeEngine:*' | grep -E 'model loaded in' | cut -c1-200
chat() { adb shell am start -n $CHAT --es prompt_b64 "$(base64 < $P | tr -d '\n')" --ez raw true --ez reset true --ei max_tokens $1 --ef temperature 0 --es tag $2 > /dev/null; }
adb logcat -c; chat 32 warmup; waitlog 'job [0-9]+ done|job [0-9]+ failed' 120; sleep 3
for r in $(seq 1 $N); do
  C=$(cool); adb logcat -c
  chat 256 $DEV-r$r
  waitlog 'job [0-9]+ done|job [0-9]+ failed' 240; sleep 2
  adb logcat -d -s 'MoeEngine:*' 'MoeDemo:*' > speed/$DEV-r$r.log
  echo "$DEV r$r [$C] $(grep -E 'job [0-9]+ done' speed/$DEV-r$r.log | sed -E 's/^[0-9-]+ [0-9:.]+ +[0-9]+ +[0-9]+ I //' | cut -c1-300)"
done
