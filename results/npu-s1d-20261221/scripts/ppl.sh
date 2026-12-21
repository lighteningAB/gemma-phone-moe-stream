#!/bin/bash
# usage: ppl.sh cpu|npu|npu-x4 [CHUNKS]  -- llama-perplexity (Android build of the patched tree, Hexagon backend) on the first CHUNKS*512 tokens of
# wikitext-2-raw test, -c 512. cpu: -dev none -ngl 0 (everything on the CPU backend). npu: -dev HTP0 -ngl 99 --no-host, GGML_HEXAGON_NHMX=0 (as the engine runs it).
cd "$(dirname "$0")/.."; source scripts/common.sh
M=$1; CH=${2:-48}; D=/data/local/tmp/gemma/npu-s1d
case $M in
  cpu)     ARGS="-dev none -ngl 0"; ENV="" ;;
  npu)     ARGS="-dev HTP0 -ngl 99 --no-host"; ENV="GGML_HEXAGON_NHMX=0" ;;
  npu-x4)  ARGS="-dev HTP0 -ngl 99 --no-host"; ENV="GGML_HEXAGON_NHMX=0 GGML_HEXAGON_MM_X4=1" ;;
esac
cool > /dev/null
adb shell "cd $D && LD_LIBRARY_PATH=. $ENV ./llama-perplexity -m $MODEL -f wiki.test.raw -c 512 --chunks $CH -t 6 $ARGS" > ppl/$M.out 2> ppl/$M.err < /dev/null
echo "$M rc=$? $(grep -E 'Final estimate' ppl/$M.err ppl/$M.out)"
