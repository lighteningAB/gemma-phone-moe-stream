#!/bin/bash
# usage: agree.sh x2|x4 N   -- moeflash-core-test --check N on 3 prompts (the app's check chat, a python question, a history question).
# Same calls as the app's first-load check (CPU 16.. N greedy words, then NPU scores teacher-forced: prompt batch + one-word steps).
cd "$(dirname "$0")/.."; source scripts/common.sh
K=$1; N=${2:-64}; D=/data/local/tmp/gemma/npu-s1d; X=0; [ $K = x4 ] && X=1
mkdir -p text/$K
for P in check-long python history; do
  cool > /dev/null
  adb shell "cd $D && LD_LIBRARY_PATH=. GGML_HEXAGON_MM_X4=$X timeout 400 ./moeflash-core-test -m $MODEL -f prompts/$P.txt --pool 0 -t 6 -c 4096 --check $N < /dev/null" > text/$K/$P.out 2> text/$K/$P.err
  echo "$K $P rc=$? $(grep -E 'metric: chk_(positions|max_gap|off_argmax|max_rank|ties|decode_off)' text/$K/$P.err | sed 's/metric: chk_//' | tr '\n' ' ')"
  gzip -9f text/$K/$P.err
done
