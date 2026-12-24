#!/bin/bash
# maptest.sh OUT core-old|core-new : the repo test driver on the NPU with --expect-mapped 2700 (E4B: 2.7 GiB of tables), 16 words
source "$(dirname "$0")/common.sh"; OUT=$1; B=$2; guard
{ echo "\$ $B -m E4B --pool 0 --device npu --expect-mapped 2700 -n 16 -f prompts/s1-history.txt"
adb shell "cd $D && LD_LIBRARY_PATH=. ./$B -m $M --pool 0 -t 6 -c 4096 --device npu --expect-mapped 2700 -n 16 -f prompts/s1-history.txt --chat < /dev/null; echo exit=\$?" 2>&1 | grep -E "load_mode|model buffer size|moeflash:|svc_load|svc_device|error|decode_tps|exit=|^[A-Z*]"; } | tee "$R/logs/$OUT.txt"
unguard $OUT
