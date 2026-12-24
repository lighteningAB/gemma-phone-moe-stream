#!/system/bin/sh
# restore.sh : after the test (also while its green or red page still shows), or after a crash or reboot. Puts the screen settings back if the test could not.
cd "$(dirname "$0")" || exit 1
alive() { [ -f pid ] && grep -q battery-run "/proc/$(cat pid)/cmdline" 2>/dev/null; } # a pid file left by a reboot may name another program
alive && [ ! -f result-page ] && { echo "the test is still running: stop.sh first"; exit 1; }
NPB_DIR="$(pwd)" sh ./settings.sh restore; r=$?; NPB_DIR="$(pwd)" sh ./settings.sh show; exit $r
