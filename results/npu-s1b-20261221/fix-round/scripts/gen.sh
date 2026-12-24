#!/bin/bash
# tap Generate (found with uiautomator after scrolling down), wait for the job's done line, screenshot to $1
# $2 = 1: first type the prompt into the empty "Test prompt" field
find_xy() { adb shell uiautomator dump /sdcard/ui.xml >/dev/null; adb shell cat /sdcard/ui.xml | python3 -c "
import sys,re
for m in re.finditer(r'text=\"$1\"[^>]*?bounds=\"\[(\d+),(\d+)\]\[(\d+),(\d+)\]\"', sys.stdin.read()):
    a,b,c,d=map(int,m.groups()); print((a+c)//2,(b+d)//2)"; }
adb shell input swipe 600 1800 600 400 300; sleep 1
if [ "$2" = 1 ]; then
  adb shell input tap $(find_xy 'Test prompt'); sleep 1
  adb shell input text 'Why%sis%sthe%ssky%sblue?%sAnswer%sin%sone%ssentence.'; sleep 1
  adb shell input keyevent 4; sleep 1
fi
XY=$(find_xy Generate)
adb logcat -c
adb shell input tap $XY
for i in $(seq 1 90); do adb logcat -d -s 'MoeEngine:*' | grep -q 'done:' && break; sleep 2; done
adb logcat -d -s 'MoeEngine:*' | grep -E 'job [0-9]+ (start|done)'
adb shell input swipe 600 900 600 1500 300; sleep 1
[ -n "$1" ] && adb exec-out screencap -p > "$1"
