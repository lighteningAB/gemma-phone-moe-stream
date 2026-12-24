#!/system/bin/sh
# status.sh : what the test is doing now
cd /data/local/tmp/gemma/npu-battery || exit 1
alive() { [ -f pid ] && grep -q battery-run "/proc/$(cat pid)/cmdline" 2>/dev/null; } # a pid file left by a reboot may name another program
if alive && [ -f result-page ]; then echo "the test is over, its result page still shows (stop.sh closes it)"; elif alive; then echo "running, pid $(cat pid)"; else echo "not running"; fi
[ -s settings.saved ] && echo "phone settings are CHANGED (restore.sh puts them back)" || echo "phone settings are as before"
D=$(ls -td logs/*/ 2>/dev/null | head -1); [ -n "$D" ] && { echo "$D"; tail -n ${1:-6} "$D"/*events.log; }
