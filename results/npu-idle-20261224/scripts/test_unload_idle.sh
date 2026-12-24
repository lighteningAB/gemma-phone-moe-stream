#!/usr/bin/env bash
# test_unload_idle.sh LABEL WAIT_S...   In the engine app on a phone (cable in): load E4B on the NPU, one short reply, wait,
# unload. The unload must return also when the NPU has gone to its idle power state (patch 0027). Example:
#   test_unload_idle.sh check 0 1 5     exit 1 if any unload did not return within 10 s or the model was not on the NPU
set -u; fail=0; A="adb shell am start -W -n dev.moeflash.engine/.MainActivity"; P=$(printf 'Name one planet.' | base64); L=$1; shift
for w in "$@"; do
 adb shell am force-stop dev.moeflash.engine; adb shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard"; adb logcat -c; $A >/dev/null 2>&1
 adb shell "am start -n dev.moeflash.demo.chat/.ChatActivity --es model gemma-4-E4B_q4_0-it --es prompt_b64 '$P' --ez raw true --ei max_tokens 8 --ef temperature 0 --es tag u" >/dev/null
 # the wait and the unload run on the phone, so that the pause is exact
 r=$(adb shell "for i in \$(seq 200); do logcat -d -s MoeDemo | grep -q '\[u\] done' && break; sleep 0.1; done; sleep $w; am start -n dev.moeflash.engine/.MainActivity --es action unload >/dev/null; for i in \$(seq 40); do logcat -d -s MoeEngine | grep -q 'model unloaded' && break; sleep 0.25; done; logcat -d -s MoeEngine | grep -E 'model unloaded|loaded in' | grep -oE 'model unloaded.*ms|dense on NPU|dense on CPU'")
 echo "$L wait=${w}s: $(echo $r | tr '\n' ' ')"; echo "$r" | grep -q unloaded || { echo "   ^ HANG (no unload in 10 s)"; fail=1; }; echo "$r" | grep -q "on NPU" || fail=1
done
adb shell am force-stop dev.moeflash.engine
exit $fail
