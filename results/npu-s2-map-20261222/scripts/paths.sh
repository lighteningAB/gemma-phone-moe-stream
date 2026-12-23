#!/bin/bash
# paths.sh BUILD REP : the paths that must not change. 26B: load, 517-token prompt + 64-token reply. E4B with Neural chip CPU: the same with 128 tokens. Then Auto again.
source "$(dirname "$0")/app.sh"; B=$1; N=paths/$B-r$2; mkdir -p "$R/logs/paths"; exec > >(tee "$R/logs/$N.txt") 2>&1
[ "$(adb shell 'sha256sum $(pm path dev.moeflash.engine | sed s/package://)' | cut -c1-12)" = "$(shasum -a 256 $APKS/$B.apk | cut -c1-12)" ] || install $B
startlog $N; guard; P=$R/../../bench/prompts/q-tides.txt
unload; adb shell "cat /data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.gguf > /dev/null"; cool; load load-26b /data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.gguf; smaps; chat m26b $P 64; chatwait m26b
unload; adb shell "$D/mapkit pc $M read" > /dev/null; engine --es action set --es dense_device cpu; cool; load load-e4b-cpu; smaps; chat e4bcpu $P 128; chatwait e4bcpu
unload; engine --es action set --es dense_device auto --es model_path "''"; sleep 1; unguard $N; stoplog $N
