#!/bin/bash
# fix round: same as ../../scripts/text.sh, binary from branch t3/npu-s1-b2 in npu-s1b2
# usage: text.sh OUTDIR TAG DEVICE(cpu|npu) X4(0|1) PROMPT [N]
# One greedy run (temperature 0) of the engine's native path (moeflash-core-test, the code libmoeflash_jni.so wraps)
# with E4B as a dense model (--pool 0) on the phone. The NPU run finds libggml-htp-v73.so next to the binary.
O=$1; T=$2; DEV=$3; X=$4; P=$5; N=${6:-96}; D=/data/localscripts/gemma/npu-s1b2; M=/data/localscripts/gemma/models/gemma-4-E4B_q4_0-it.gguf
cool() { for i in $(seq 1 40); do t=$(adb shell cat /sys/class/thermal/thermal_zone3/temp); [ "$t" -le ${COOL:-37000} ] && break; sleep 10; done; echo "shell_max=$t"; }
echo "== $T $P $(cool)"
adb shell "cd $D && LD_LIBRARY_PATH=. GGML_HEXAGON_MM_X4=$X timeout 400 ./moeflash-core-test -m $M -f /data/localscripts/gemma/bench/prompts/$P.txt --trim-newline --pool 0 -t 6 -c 4096 -n $N --device $DEV < /dev/null" > $O/$P-$T.out 2> $O/$P-$T.err
echo "rc=$? $(grep -E 'svc_device|prompt_tps|decode_tps|metric: n_gen' $O/$P-$T.err | tr '\n' ' ')"
