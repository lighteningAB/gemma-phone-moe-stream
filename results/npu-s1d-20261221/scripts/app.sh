#!/bin/bash
# Engine app steps on Phone 3 (debug APK of branch t3/npu-s1-c2). Run from results/npu-s1c-20261221/fix-round.
#   app.sh am EXTRAS...      am start MainActivity with the extras (e.g. --es action set --es dense_device npu)
#   app.sh waitload TAG      wait for the load (and NPU check) to end; save the log as screens/TAG.log
#   app.sh wait REGEX        wait until a MoeEngine log line matches REGEX (up to 3 min)
#   app.sh shot TAG          screenshot of the engine screen (top) as screens/TAG.png
#   app.sh gen TAG           type a prompt into the test box, tap Generate, wait for the reply; screens/TAG-gen.{log,png}
#   app.sh prefs TAG         the app's npu_check and engine SharedPreferences, appended to screens/TAG.log
export ANDROID_SERIAL="${ANDROID_SERIAL:?set ANDROID_SERIAL to the phone adb serial}"; A=dev.moeflash.engine/.MainActivity
mkdir -p screens
case $1 in
  am) shift; adb shell am start -n $A "$@" > /dev/null; sleep 2 ;;
  wait)
    for i in $(seq 1 90); do adb logcat -d -s 'MoeEngine:*' | grep -qE "$2" && exit 0; sleep 2; done; echo "timeout waiting for $2" >&2; exit 1 ;;
  waitload)
    for i in $(seq 1 90); do adb logcat -d -s 'MoeEngine:*' | grep -qE 'model loaded in|control failed|load failed' && break; sleep 2; done
    sleep 2
    adb logcat -d -s 'MoeEngine:*' 'moeflash-jni:*' | grep -vE 'is a normal token|control-looking' > screens/$2.log
    grep -E 'NPU check|NPU:|no verdict|model loaded|model unloaded|failed|settings|neural chip|fallback' screens/$2.log ;;
  shot) adb shell am start -n $A > /dev/null; sleep 2; adb exec-out screencap -p > screens/$2.png; echo screens/$2.png ;;
  prefs)
    { echo "--- shared_prefs"; adb shell run-as dev.moeflash.engine cat shared_prefs/engine.xml shared_prefs/npu_check.xml; } >> screens/$2.log
    tail -12 screens/$2.log ;;
  gen)
    adb logcat -c
    find() { adb shell uiautomator dump /sdcard/ui.xml > /dev/null; U=$(mktemp); adb pull /sdcard/ui.xml $U > /dev/null; python3 -I scripts/ui-find.py $U "$1"; }
    # type into the test prompt box (clear it first), hide the keyboard, then find Generate (the screen may have scrolled)
    adb shell input tap $(find 'hint="Test prompt"'); sleep 1
    adb shell input keyevent KEYCODE_MOVE_END; for i in $(seq 1 60); do adb shell input keyevent KEYCODE_DEL; done
    adb shell input text "Explain%sin%sthree%ssentences%show%sa%srainbow%sforms."; sleep 1
    adb shell input keyevent 111; sleep 1
    adb shell input tap $(find 'text="Generate"')
    for i in $(seq 1 90); do adb logcat -d -s 'MoeEngine:*' | grep -qE 'job [0-9]+ (done|failed)' && break; sleep 2; done
    sleep 1
    adb logcat -d -s 'MoeEngine:*' > screens/$2-gen.log; grep -E 'job [0-9]+ (done|failed)' screens/$2-gen.log
    adb shell input swipe 600 2200 600 600 300; sleep 1   # scroll to the reply
    adb exec-out screencap -p > screens/$2-gen.png ;;
esac
