#!/bin/bash
# usage: bench.sh OUTDIR ROUNDS -- llama-bench pp512 (and tg64 once per run) for stock (x2) and 4-row (x4) kernels, alternating order, phone cooled before each run
O=$1; R=${2:-3}; D=/data/local/tmp/gemma/npu-s1a; M=/data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf
mkdir -p $O
cool() { for i in $(seq 1 60); do t=$(adb shell cat /sys/class/thermal/thermal_zone3/temp); [ "$t" -le ${COOL:-31000} ] && break; sleep 10; done; echo "shell_max=$t"; }
one() { tag=$1; x=$2; r=$3
  c=$(cool)
  adb shell "cd $D && GGML_HEXAGON_NHMX=0 GGML_HEXAGON_MM_X4=$x ./llama-bench -m $M -dev HTP0 -ngl 99 --no-host 1 -p 512 -n 64 -r 1 -o json < /dev/null" > $O/$tag-$r.json 2> $O/$tag-$r.err
  echo "$tag r$r $c $(python3 -c "import json,sys; d=json.load(open('$O/$tag-$r.json')); print(' '.join(f\"{('pp'+str(e['n_prompt'])) if e['n_prompt'] else ('tg'+str(e['n_gen']))}={e['avg_ts']:.2f}\" for e in d))")"
}
for r in $(seq 1 $R); do
  if [ $((r % 2)) = 1 ]; then one x2 0 $r; one x4 1 $r; else one x4 1 $r; one x2 0 $r; fi
done
