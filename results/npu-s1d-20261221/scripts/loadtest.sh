#!/bin/bash
# usage: loadtest.sh cpu|npu-check|npu-cached TAG
#  cpu:        Neural chip CPU, unload, Load -> "model loaded in" (plain CPU load)
#  npu-check:  Neural chip Auto (auto = NPU here), `npu_check clear`, unload, Load -> CPU reference + NPU load + NPU scores
#  npu-cached: Neural chip Auto, check already passed (kept), unload, Load -> NPU load without the check
# Writes speed/load-TAG.log (MoeEngine + moeflash-jni lines of that load).
cd "$(dirname "$0")/.."; source scripts/common.sh
MODE=$1; TAG=$2
case $MODE in cpu) DEV=cpu ;; *) DEV=auto ;; esac
am_engine --es action set --es dense_device $DEV --es model_path $MODEL
am_engine --es action unload; sleep 4
[ $MODE = npu-check ] && { am_engine --es npu_check clear; sleep 3; }
C=$(cool); adb logcat -c
am_engine --es action load
waitlog 'model loaded in|load failed|control failed' 180; sleep 2
adb logcat -d -s 'MoeEngine:*' 'moeflash-jni:*' | grep -vE 'is a normal token|control-looking' > speed/load-$TAG.log
echo "$MODE $TAG [$C] $(grep -E 'model loaded in|NPU check' speed/load-$TAG.log | sed -E 's/^[0-9-]+ [0-9:.]+ +[0-9]+ +[0-9]+ I //' | cut -c1-260 | tr '\n' '|')"
