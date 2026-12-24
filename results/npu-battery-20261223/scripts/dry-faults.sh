#!/usr/bin/env bash
# dry-faults.sh [case...] : cable-in tests of every stop, on the phone, in TEST mode (NPU only, seconds-long phases).
# After each case: the right reason was logged, no program is left, all phone settings are as before. Faults are played
# through the file TEST-inject; they can only make a reading worse (a real 45 C still stops the test).
# The case "reboot" restarts the phone in the middle of a run; it only runs when named.
set -uo pipefail
D=/data/local/tmp/gemma/npu-battery; HERE="$(cd "$(dirname "$0")/.." && pwd)"; FAILS=0
sh_() { adb shell "cd $D && $*"; }
# left out of the comparison: automatic brightness, and three values Android itself writes as the battery changes
all_settings() { for t in system secure global; do adb shell settings list $t | sed "s/^/$t /"; done | grep -vE '^(system screen_brightness|system charging_slowly_counts|global shutdown_battery_level|global shutdown_battery_voltage)=' | sort; }
inject() { if [ $# = 0 ]; then sh_ rm -f TEST-inject; else sh_ "printf '%s\n' $* > TEST-inject.new && mv TEST-inject.new TEST-inject && echo \"  fault $*: written at \$(date +%T)\""; fi; }
start() { L=$(sh_ "sh start-test.sh --modes ${MODE:-npu} --rounds 1 --no-preflight --sign 2 --phases 1,2,4,1,4,1 $*") || { echo "start refused: $L"; return 1; }; }
seen() { for _ in $(seq "${2:-100}"); do sh_ "grep -hE '$1' $L/TEST-events.log" 2>/dev/null && return 0; sleep 0.5; done; echo "NOT SEEN: $1"; return 1; }
ok() { if "$@"; then :; else echo "  FAILED: $*"; FAILS=$((FAILS + 1)); fi; }
finish() { # expected event
  ok seen "$1" "${2:-100}"; ok seen "watchdog_exit" 60 > /dev/null; inject
  ok test -z "$(sh_ 'pgrep -f "[s]plit-gate --mode|[b]attery-run --detached"')"
  all_settings | diff "$T/before" - && echo "  settings: identical to before (all $(wc -l < "$T/before" | tr -d ' ') of them)" || { echo "  FAILED: settings differ"; FAILS=$((FAILS + 1)); }
}
T="$(mktemp -d)"; trap 'rm -rf "$T"; inject' EXIT; inject; all_settings > "$T/before"
CASES=("$@"); [ $# -gt 0 ] || CASES=(unplug power heat memory level total screen stop crash hang bothdead restart dogdead leak split refuse badread silent notemp stuck button front page)
for c in "${CASES[@]}"; do echo "== $c ($(date +%T))"
  case $c in
  unplug)  inject power=in; start; ok seen waiting_for_unplug; sleep 6; ok sh_ "! grep -q run_start $L/TEST-events.log" && echo "  waited 6 s with power in, no run started"; inject power=out; ok seen run_start; finish "end good=1 .*finished" ;;
  power)   start; ok seen run_start; sleep 5; inject power=in; ok seen "run_end .*valid=0 why=power_returned"; finish "end good=0 .*power_returned settings_restored=1" ;;
  heat)    start; ok seen run_start; sleep 5; inject temp=45000; ok seen "run_end .*valid=0 why=battery_45C"; finish "end .*battery_45C settings_restored=1" ;;
  memory)  start; ok seen run_start; sleep 5; inject mem=400000; ok seen "run_end .*valid=0 why=memory_below"; finish "end .*memory_below_500MB settings_restored=1" ;;
  level)   start; ok seen run_start; sleep 5; inject level=29; ok seen "run_end .*valid=0 why=battery_below"; finish "end .*battery_below_30_percent settings_restored=1" ;;
  total)   start --rounds 3 --total 45; ok seen "run_end n=1 .*valid=1"; finish "end good=[12] wanted=3 reason=total_time_limit settings_restored=1" 160 ;;
  screen)  start; ok seen run_start; sleep 5; inject screen=off; ok seen "run_end n=1 .*valid=0 why=screen_off"; inject; ok seen "run_end n=2 .*valid=1"; finish "end good=1 .*finished" ;;
  stop)    start; ok seen run_start; sleep 5; sh_ sh stop.sh; ok seen "run_end .*valid=0 why=stopped_by_command"; finish "end .*stopped_by_command settings_restored=1" ;;
  crash)   start; ok seen run_start; sleep 5; sh_ 'kill -9 $(cat pid)'; ok seen "watchdog supervisor_died"; finish "end good=-1 .*watchdog settings_restored=1" ;;
  hang)    start; ok seen run_start; sleep 5; inject hang=1; ok seen "watchdog supervisor_hung" 180; finish "end good=-1 .*watchdog settings_restored=1" ;;
  bothdead) start; ok seen run_start; sleep 5; sh_ 'pkill -9 -f "[b]attery-run --detached"'; sleep 1; echo "  after killing both: $(sh_ sh status.sh 0 | sed -n 2p)"
           ok test -z "$(sh_ 'pgrep -f "[s]plit-gate --mode"')"; sh_ sh restore.sh | sed 's/^/  /'
           all_settings | diff "$T/before" - && echo "  settings: identical to before" || FAILS=$((FAILS + 1)) ;;
  restart) start; ok seen run_start; sleep 5; sh_ 'pkill -9 -f "[b]attery-run --detached"'; sleep 1; echo "  both killed, saved values: $(sh_ cat settings.saved | tr '\n' ' ')" # the second start must not save our own values
           start; ok seen run_start; finish "end good=1 .*finished settings_restored=1" ;;
  dogdead) start --rounds 2; ok seen run_start; sleep 5; sh_ 'kill -9 $(cut -d" " -f4 /proc/$(cat pid)/stat)'; ok seen watchdog_lost; ok seen "end good=2 .*finished settings_restored=1"; ok seen "exit rc=0"
           all_settings | diff "$T/before" - && echo "  settings: identical to before" || FAILS=$((FAILS + 1)) ;;
  leak)    inject ua=-3000000; start; ok seen "no_start mean_ua=-3000000"; ok sh_ "! grep -q run_start $L/TEST-events.log"; inject temp=42000; ok seen "order runs"; inject temp=42000 ua=-3000000; finish "end good=0 .*power_leaves_the_phone settings_restored=1" 120 ;;
  split)   MODE=split-cpu; start; MODE=; ok seen "run_end n=1 .*valid=1"; sh_ "grep -h 'E rep phase=reply' $L/TEST-run-01-split-cpu.log" | cut -c1-150; finish "end good=1 .*finished settings_restored=1" ;;
  badread) start; ok seen run_start; sleep 5; inject bad_battery=1 bad_temp=1; ok seen "no_answer what=battery_service in_a_row=1"; ok seen "no_answer what=temperature in_a_row=1"; finish "end good=1 .*finished settings_restored=1" ;;
  silent)  start; ok seen run_start; sleep 5; inject bad_battery=3; ok seen "run_end .*valid=0 why=battery_service_silent"; finish "end good=0 .*battery_service_silent settings_restored=1" ;;
  notemp)  start; ok seen run_start; sleep 5; inject bad_temp=3; ok seen "run_end .*valid=0 why=battery_temperature_unreadable"; finish "end good=0 .*battery_temperature_unreadable settings_restored=1" ;;
  stuck)   start --phases 1,2,4,1,60,1; ok seen run_start; sleep 5; inject stuck=1 temp=45000; ok seen "model_program_stuck" 200; finish "end good=0 .*model_program_stuck_after_battery_45C settings_restored=1" ;; # the kill is left out: stands for a program that ignores it. It ends with the runner. The long reply keeps it alive past the 30 s the runner waits
  button)  start --rounds 2; ok seen "run_end n=1 .*valid=1"; inject temp=42000; sleep 4; adb shell input keyevent KEYCODE_SLEEP; ok seen screen_lost 20; ok seen screen_back 40; inject; finish "end good=2 .*finished settings_restored=1" 160 ;;
  front)   start; ok seen run_start; ok seen "front .*at=idle:start .*page=ok"; adb shell cmd statusbar expand-notifications; ok seen "front .*page=covered"; ok seen "run_end n=1 .*valid=1 .*covered=1"; finish "end good=1 .*finished settings_restored=1"; adb shell cmd statusbar collapse ;;
  page)    start --sign 120; ok seen 'page "Finished"'; sleep 2; adb exec-out screencap -p > "$HERE/screens/green-finished-TEST.png"; sh_ sh restore.sh | head -1; sh_ sh stop.sh; ok seen "sign_end closed_by_command"; finish "end good=1 .*finished settings_restored=1" ;;
  reboot)  start; ok seen run_start; sleep 5; adb reboot; adb wait-for-device; until [ "$(adb shell getprop sys.boot_completed | tr -d '\r')" = 1 ]; do sleep 2; done; sleep 10
           sh_ sh status.sh 1; sh_ sh restore.sh | sed 's/^/  /'; diff <(grep -vE '^(global boot_count|global essential_notification_rules|secure restart_nap_after_start)=' "$T/before") <(all_settings | grep -vE '^(global boot_count|global essential_notification_rules|secure restart_nap_after_start)=') && echo "  settings: identical to before, apart from three values Android writes at a restart" || FAILS=$((FAILS + 1)) ;;
  refuse)  sh_ "sh start.sh --test"; sh_ "./battery-run --modes npu --phases 1,1,1,1,1,1" 2>&1 | head -1; sh_ "./battery-run --modes npu --no-preflight" 2>&1 | head -1
           inject power=out; sh_ "sh start.sh" 2>&1 | head -1; inject; inject level=29; sh_ "sh start-test.sh"; inject
           ok sh_ '! pgrep -f "[b]attery-run --detached"' ;;
  esac
done
echo; [ $FAILS = 0 ] && echo "ALL CASES PASSED" || echo "$FAILS CHECKS FAILED"; exit $((FAILS > 0))
