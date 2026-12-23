#!/bin/bash
# loadmode.sh : llama.cpp's own load_mode line for each path, old and new core (the repo test driver, same native code as the app), one token each
source "$(dirname "$0")/common.sh"; mkdir -p "$R/logs/paths"; guard; M26=/data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.gguf
for B in core-old core-new; do for C in "26B:-m $M26 --pool 4096 --gpu off" "E4B-CPU:-m $M --pool 0 --device cpu" "E4B-NPU:-m $M --pool 0 --device npu"; do
  echo "== $B ${C%%:*}"; adb shell "cd $D && LD_LIBRARY_PATH=. ./$B ${C#*:} -t 6 -c 4096 -n 2 --chat -f prompts/s1-history.txt < /dev/null" 2>&1 | grep -E "load_mode|model buffer size|svc_load|^error"
done; done | tee "$R/logs/paths/loadmode.txt"; unguard paths/loadmode
