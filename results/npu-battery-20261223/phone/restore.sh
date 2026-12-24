#!/system/bin/sh
# restore.sh : after the test (also while its green or red page still shows), or after a crash or reboot. Puts the screen settings back if the test could not.
cd /data/local/tmp/gemma/npu-battery || exit 1
alive() { [ -f pid ] && grep -q battery-run "/proc/$(cat pid)/cmdline" 2>/dev/null; } # a pid file left by a reboot may name another program
alive && [ ! -f result-page ] && { echo "the test is still running: stop.sh first"; exit 1; }
sh ./settings.sh restore; r=$?; sh ./settings.sh show; exit $r
