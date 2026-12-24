#!/bin/bash
# The app's check chat (calib/check-prompt/long.txt, 189 tokens with E4B's template) through the shell driver, NPU
# good and with HMX on. Output calib/good/check-long.{out,err.gz} and calib/hmx/check-long.{out,err.gz}.
D=/data/local/tmp/gemma/npu-s1c2; M=/data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf
adb push calib/check-prompt/long.txt $D/prompts/check-long.txt > /dev/null
for MODE in good hmx; do
  ENV=""; EXTRA=""; [ $MODE = hmx ] && { ENV="GGML_HEXAGON_NHMX=1"; EXTRA="--test-allow-hmx"; }
  mkdir -p calib/$MODE
  adb shell "cd $D && LD_LIBRARY_PATH=. $ENV timeout 300 ./moeflash-core-test -m $M -f prompts/check-long.txt --pool 0 -t 6 -c 4096 --check 16 $EXTRA < /dev/null" > calib/$MODE/check-long.out 2> calib/$MODE/check-long.err
  echo "$MODE check-long rc=$? $(grep -E 'metric: chk_' calib/$MODE/check-long.err | sed 's/metric: chk_//' | tr '\n' ' ')"
  gzip -9f calib/$MODE/check-long.err
done
