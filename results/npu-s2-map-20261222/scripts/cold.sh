#!/bin/bash
# cold.sh BUILD REP : worst case for mapped tables without killing the engine. For each of two prompts whose text the engine has not seen since the load:
# grow slowly to 1100 MB available twice (Android drops the tables), throw the rest of the file out of the page cache, then run the request with the file
# dropped again every 0.3 s during the whole job: every row not touched yet comes from flash. Then the same request again, calm.
[ $# -ge 2 ] || { echo "BUILD and REP needed"; exit 2; }; source "$(dirname "$0")/app.sh"; B=$1; N=cold/$B-r$2; mkdir -p "$R/logs/cold"; exec > >(tee "$R/logs/$N.txt") 2>&1
[ "$(adb shell 'sha256sum $(pm path dev.moeflash.engine | sed s/package://)' | cut -c1-12)" = "$(shasum -a 256 $APKS/$B.apk | cut -c1-12)" ] || install $B
cool; startlog $N; guard; engine --es action set --es dense_device auto
one() { unload; load load-$1 | cut -c1-60; P0=$(adb shell pidof dev.moeflash.engine); adb shell "for i in 1 2; do $D/mapkit ramp 256 400 11000 | grep RESULT; done; $D/mapkit pc $M drop"
  adb shell "for i in \$(seq 150); do $D/mapkit pc $M drop > /dev/null; sleep 0.3; done" & DR=$!
  chat cold-$1 $2 $3; chatwait cold-$1; kill $DR; adb shell "$D/mapkit pc $M stat"; echo "same engine process: $([ "$P0" = "$(adb shell pidof dev.moeflash.engine)" ] && echo yes || echo NO)"
  chat calm-$1 $2 $3; chatwait calm-$1; }
one q517 $R/../../bench/prompts/q-tides.txt 256; one p2000 $R/prompts/p2000.txt 160
unguard $N; stoplog $N
