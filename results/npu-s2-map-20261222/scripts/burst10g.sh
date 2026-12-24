#!/bin/bash
# burst10g.sh BUILD REP : worst case for mapped tables. For each of two prompts: a calm reply; then the tables are thrown out completely (squeeze until the engine
# has no table page mapped, then posix_fadvise DONTNEED on the file) and the same request runs again, with the file dropped again every 0.3 s all the time
# (a page the engine is using cannot be dropped that way; every row it has not touched since must come from flash).
[ $# -ge 2 ] || { echo "BUILD and REP needed"; exit 2; }; source "$(dirname "$0")/app.sh"; B=$1; N=burst10g/$B-r$2; mkdir -p "$R/logs/burst10g"; exec > >(tee "$R/logs/$N.txt") 2>&1
[ "$(adb shell 'sha256sum $(pm path dev.moeflash.engine | sed s/package://)' | cut -c1-12)" = "$(shasum -a 256 $APKS/$B.apk | cut -c1-12)" ] || install $B
cool; startlog $N; guard; engine --es action set --es dense_device auto; unload; load load
one() { chat calm-$1 $2 $3; chatwait calm-$1
  adb shell input keyevent KEYCODE_HOME; sleep 2; adb shell "$D/mapkit squeeze 1200 4; $D/mapkit pc $M drop"; echo "engine alive: $(adb shell pidof dev.moeflash.engine)"
  adb shell "(while true; do $D/mapkit pc $M drop > /dev/null; sleep 0.3; done) & P=\$!; sleep 60; kill \$P" & DR=$!
  chat cold-$1 $2 $3; chatwait cold-$1; adb shell "$D/mapkit pc $M stat"; wait $DR; }
one q517 $R/../../bench/prompts/q-tides.txt 256; one p2000 $R/prompts/p2000.txt 160
unguard $N; stoplog $N
