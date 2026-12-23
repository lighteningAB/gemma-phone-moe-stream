#!/bin/bash
# Engine app steps on Phone 3 (debug APK of this branch). Run from results/npu-s1c-20261221.
#   app.sh am EXTRAS...      am start MainActivity with the extras (e.g. --es action set --es dense_device npu)
#   app.sh waitload TAG      wait for the load (and NPU check) to end; save the log as app/TAG.log
#   app.sh shot TAG          screenshot of the engine screen (top) as app/TAG.png
#   app.sh gen TAG           type a prompt into the test box, tap Generate, wait for the reply; app/TAG-gen.{log,png}
A=dev.moeflash.engine/.MainActivity
case $1 in
  am) shift; adb shell am start -n $A "$@" > /dev/null; sleep 2 ;;
  waitload)
    for i in $(seq 1 90); do adb logcat -d -s 'MoeEngine:*' | grep -qE 'model loaded in|control failed|load failed' && break; sleep 2; done
    sleep 2
    adb logcat -d -s 'MoeEngine:*' 'moeflash-jni:*' | grep -vE 'is a normal token|control-looking' > app/$2.log
    grep -E 'NPU check|model loaded|model unloaded|failed|settings|neural chip' app/$2.log ;;
  shot) adb shell am start -n $A > /dev/null; sleep 2; adb exec-out screencap -p > app/$2.png; echo app/$2.png ;;
  gen)
    adb logcat -c
    find() { adb shell uiautomator dump /sdcard/ui.xml > /dev/null; U=$(mktemp); adb pull /sdcard/ui.xml $U > /dev/null; python3 scripts/ui-find.py $U "$1"; }
    # type into the test prompt box (clear it first), hide the keyboard, then find Generate (the screen may have scrolled)
    adb shell input tap $(find 'hint="Test prompt"'); sleep 1
    adb shell input keyevent KEYCODE_MOVE_END; for i in $(seq 1 60); do adb shell input keyevent KEYCODE_DEL; done
    adb shell input text "Explain%sin%sthree%ssentences%show%sa%srainbow%sforms."; sleep 1
    adb shell input keyevent 111; sleep 1
    adb shell input tap $(find 'text="Generate"')
    for i in $(seq 1 90); do adb logcat -d -s 'MoeEngine:*' | grep -qE 'job [0-9]+ (done|failed)' && break; sleep 2; done
    sleep 1
    adb logcat -d -s 'MoeEngine:*' > app/$2-gen.log; grep -E 'job [0-9]+ (done|failed)' app/$2-gen.log
    adb shell input swipe 600 2200 600 600 300; sleep 1   # scroll to the reply
    adb exec-out screencap -p > app/$2-gen.png ;;
esac
