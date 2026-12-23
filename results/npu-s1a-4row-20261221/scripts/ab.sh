#!/bin/bash
# usage: ab.sh OUTDIR TAG X4(0|1) PROMPT [N] -- one greedy NPU run (HVX only, no host buffer) of the patched build on the phone
O=$1; T=$2; X=$3; P=$4; N=${5:-64}; D=/data/local/tmp/gemma/npu-s1a; M=/data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf
cool() { for i in $(seq 1 40); do t=$(adb shell cat /sys/class/thermal/thermal_zone3/temp); [ "$t" -le ${COOL:-37000} ] && break; sleep 10; done; echo "shell_max=$t"; }
echo "== $T $P $(cool)"
adb shell "cd $D && GGML_HEXAGON_NHMX=0 GGML_HEXAGON_MM_X4=$X timeout 400 ./llama-completion -m $M -f /data/local/tmp/gemma/bench/prompts/$P.txt -n $N -c 4096 --temp 0 --seed 1 -no-cnv --no-display-prompt --device HTP0 -ngl 99 --no-host < /dev/null" > $O/$P-$T.out 2> $O/$P-$T.err
echo "rc=$? $(grep -E 'prompt eval time|  eval time' $O/$P-$T.err | sed 's/^.*(//; s/).*//' | tr '\n' ' ')"
