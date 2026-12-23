#!/bin/bash
# moe26.sh BUILD REP : 26B only (its load arguments are the same in both builds): file read once, 34 C, load, 517-token prompt + 64-token reply, twice
[ $# -ge 2 ] || { echo "BUILD and REP needed"; exit 2; }; source "$(dirname "$0")/app.sh"; B=$1; N=moe26/$B-r$2; mkdir -p "$R/logs/moe26"; exec > >(tee "$R/logs/$N.txt") 2>&1
install $B; startlog $N; guard; P=$R/../../bench/prompts/q-tides.txt; G=/data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.gguf
unload; adb shell "cat $G > /dev/null"; cool; load load-26b $G; chat first $P 64; chatwait first; cool; chat second $P 64; chatwait second
unload; engine --es action set --es model_path "''"; sleep 1; unguard $N; stoplog $N
