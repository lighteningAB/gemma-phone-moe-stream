#!/bin/bash
# agree.sh BIN : S1's same-next-word check (moeflash-core-test --check 64) on S1's 3 prompts and the ~2,000-token one
source "$(dirname "$0")/common.sh"; B=$1; mkdir -p "$R/logs/agree"; guard
for P in s1-check-long s1-python s1-history p2000; do
  adb shell "cd $D && LD_LIBRARY_PATH=. ./$B -m $M -f prompts/$P.txt --pool 0 -t 6 -c 4096 --check 64 < /dev/null" > "$R/logs/agree/$B-$P.err" 2>&1
  echo "$B $P load_modes=$(grep -o 'load_mode = [a-z]*' $R/logs/agree/$B-$P.err | cut -d' ' -f3 | tr '\n' ' ') $(grep -E 'metric: chk_(prompt_tokens|positions|max_gap|off_argmax|max_rank|ties)|^error' "$R/logs/agree/$B-$P.err" | sed 's/metric: chk_//' | tr '\n' ' ')"
done | tee "$R/logs/agree/$B-summary.txt"; unguard agree/$B; gzip -f "$R"/logs/agree/$B-*.err
