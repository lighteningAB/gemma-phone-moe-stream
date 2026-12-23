#!/bin/bash
# speed.sh ROUND BUILD... : for each BUILD: install, warm load, untimed warm-up reply, cool to 34 C, one timed reply (S1's q-tides prompt, 517 tokens in, 256 out);
# then load times: unload + Load with the file in the page cache, and with the file dropped from the page cache first (mapkit pc drop)
source "$(dirname "$0")/app.sh"; K=$1; shift; mkdir -p "$R/logs/speed"
for B in "$@"; do N=speed/$B-r$K; { install $B; startlog $N; guard; engine --es action set --es dense_device auto; load load-warm
  chat warmup $R/../../bench/prompts/q-tides.txt 32; chatwait warmup; cool; chat timed $R/../../bench/prompts/q-tides.txt 256; chatwait timed
  unload; adb shell "$D/mapkit pc $M read"; cool; load load-cached
  unload; adb shell "$D/mapkit pc $M drop"; load load-dropped; unload; unguard $N; stoplog $N; } 2>&1 | tee "$R/logs/$N.txt"; done
