#!/bin/bash
# usage: prof.sh X4 -- per-op profile of E4B prompt reading (long-cut600) on the NPU, print MUL_MAT time
S="${OUT:-.}"  # prof/ is written here
x=$1; mkdir -p $S/prof
adb shell "cd /data/local/tmp/gemma/npu-s1a && GGML_HEXAGON_NHMX=0 GGML_HEXAGON_MM_X4=$x GGML_HEXAGON_PROFILE=1 timeout 400 ./llama-completion -m /data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf -f /data/local/tmp/gemma/bench/prompts/long-cut600.txt -n 1 -c 4096 --temp 0 --seed 1 -no-cnv --no-display-prompt --device HTP0 -ngl 99 --no-host -v < /dev/null" > $S/prof/x$x.out 2> $S/prof/x$x.err
python3 -I - $S/prof/x$x.err $x <<'PY'
import sys,re,collections
by=collections.Counter(); tot=0
for l in open(sys.argv[1],errors='replace'):
    m=re.search(r'profile-op ([A-Z_0-9+]+)\|.*\|usec (\d+)',l)
    if not m or 'OPBATCH' in l: continue
    u=int(m[2]); tot+=u; by[m[1]]+=u
pp=re.search(r'prompt eval time = +([\d.]+) ms / +(\d+)',open(sys.argv[1],errors='replace').read())
print(f"[x4={sys.argv[2]}] all ops {tot/1000:7.1f} ms  prompt {int(pp[2])/float(pp[1])*1000:6.1f} t/s  ", ' '.join(f"{k}={v/1000:.0f}" for k,v in by.most_common(5)))
PY
