#!/system/bin/sh
# stop.sh : ends a running test cleanly; finished runs are kept, settings are put back. While the green or red page shows: closes that.
cd /data/local/tmp/gemma/npu-battery || exit 1
alive() { [ -f pid ] && grep -q battery-run "/proc/$(cat pid)/cmdline" 2>/dev/null; } # a pid file left by a reboot may name another program
alive || { echo "no test is running"; exit 0; }
[ -f result-page ] && over=1 || over=
kill -TERM "$(cat pid)"
i=0; while [ $i -lt 60 ]; do # a run ends within seconds; a stuck model program is given up after 30 s
  if [ $over ]; then alive || { echo "the result page is closed"; exit 0; }
  elif [ -f result-page ]; then echo "stopped, the settings are back; the result page shows for up to 20 minutes (stop.sh again closes it)"; exit 0
  else alive || { echo "stopped"; exit 0; }; fi
  sleep 1; i=$((i + 1))
done; echo "asked it to stop, but it has not ended after a minute: see status.sh"; exit 1
