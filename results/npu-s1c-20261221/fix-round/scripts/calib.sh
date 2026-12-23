#!/bin/bash
# The app's NPU first-load check through the shell driver (moeflash-core-test --check $N: the same moeflash_greedy and
# moeflash_score calls EngineHost.loadChecked makes; now the prompt in one batch, then one-token decode steps) for each
# prompt in ../calib/prompts. E4B dense, NPU HVX only (good) or with HMX on (GGML_HEXAGON_NHMX=1, broken on v73).
# usage: calib.sh good|hmx [N, default 16]   (run from results/npu-s1c-20261221/fix-round)
MODE=$1; N=${2:-16}; D=/data/local/tmp/gemma/npu-s1c2; M=/data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf
ENV=""; EXTRA=""
[ "$MODE" = hmx ] && { ENV="GGML_HEXAGON_NHMX=1"; EXTRA="--test-allow-hmx"; }
OUT=calib/$MODE$([ "$N" = 16 ] || echo "-$N"); mkdir -p "$OUT"
for f in ../calib/prompts/*.txt; do
  P=$(basename "$f" .txt)
  adb shell "cd $D && LD_LIBRARY_PATH=. $ENV timeout 300 ./moeflash-core-test -m $M -f prompts/$P.txt --pool 0 -t 6 -c 4096 --check $N $EXTRA < /dev/null" > "$OUT/$P.out" 2> "$OUT/$P.err"
  echo "$MODE $P rc=$? $(grep -E 'metric: chk_' "$OUT/$P.err" | sed 's/metric: chk_//' | tr '\n' ' ')"
  gzip -9f "$OUT/$P.err"   # scripts/calib-summary.py reads the .err.gz files
done
