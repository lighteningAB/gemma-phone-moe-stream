#!/usr/bin/env bash
# MODEL = granite-3.1-1b-a400m-instruct-Q4_0.gguf; T = moeflash-core-test built for the Mac (see README.md)
G=${MODEL:?}; T=${T:-build/g9-logs/host-core-test}; D=build/g9-logs/mac; mkdir -p $D; P=bench/prompts/prose-turn.txt
COM=(-m $G --pool 256 -k 8 -t 4 -c 2048 -f $P -n 24)
H=(--gpu auto --stage host --test-zone 40 --test-min-tokens 16)
$T "${COM[@]}" --gpu off > $D/A.out 2> $D/A.err; echo A $?
$T "${COM[@]}" --gpu auto --stage host > $D/E.out 2> $D/E.err; echo E $?
$T "${COM[@]}" "${H[@]}" > $D/B.out 2> $D/B.err; echo B $?
$T "${COM[@]}" "${H[@]}" --test-fail 5 --jobs 2 > $D/C.out 2> $D/C.err; echo C $?
$T "${COM[@]}" "${H[@]}" --jobs 2 --cache --release-after > $D/F.out 2> $D/F.err; echo F $?
$T "${COM[@]}" "${H[@]/40/60}" > $D/H.out 2> $D/H.err; echo H $?
$T "${COM[@]}" "${H[@]}" --test-fail 3 --jobs 2 > $D/I.out 2> $D/I.err; echo I $?
for f in A E B C F H I; do echo "== $f"; grep -E "metric: (j1_)?svc_(route|why|gpu_rows|ubatch|fell_back|error|jobs_failed|n_prompt_eval)=|^job|moe-hybrid:|^error" $D/$f.err | tr '\n' '|' | cut -c1-900; echo; echo "ids0 $(grep "moe_tok: i=" $D/$f.err | awk '{print $3}' | tr '\n' ' ' | md5) ids1 $(grep "moe_tok: j1_" $D/$f.err | awk '{print $3}' | sed 's/j1_//' | tr '\n' ' ' | md5)"; done
