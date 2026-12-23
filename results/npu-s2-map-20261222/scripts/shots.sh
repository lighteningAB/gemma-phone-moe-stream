#!/bin/bash
# shots.sh STOCK_CHAT_APK : installs new.apk and the stock chat app; screenshots of the check, the engine on the NPU and a chat reply
source "$(dirname "$0")/app.sh"; S=${S:-$R/screens}
adb install -r $APKS/new.apk; adb install -r "$1"
adb shell input keyevent KEYCODE_WAKEUP; adb shell wm dismiss-keyguard; guard; cool 36000
engine --es action set --es dense_device auto --es model_path $M; sleep 1; engine --es npu_check clear; sleep 1
adb shell dumpsys window | grep mCurrentFocus
adb logcat -b main -c; engine --es action load; sleep 5; adb exec-out screencap -p > $S/1-engine-checking.png
waitlog 'model loaded in|control failed' 60; sleep 2; adb exec-out screencap -p > $S/2-engine-npu-after-check.png
adb logcat -d -s 'MoeEngine:*' 'moeflash-native:*' | grep -E 'NPU check|model loaded|mapped from' | cut -c1-420 | tee $S/2-engine-npu-after-check.log
adb logcat -b main -c; adb shell am start -n $CHAT --es prompt_b64 "$(printf 'Why do the tides change twice a day? Explain in a short paragraph.' | base64)" --ez reset true --ei max_tokens 256 --ef temperature 0 > /dev/null
waitlog 'job [0-9]+ (done|failed)' 90; sleep 2; adb exec-out screencap -p > $S/3-demo-chat-reply.png
adb logcat -d -s 'MoeEngine:*' 'MoeDemo:*' | grep -E 'job [0-9]+ (done|failed)' | cut -c1-420 | tee $S/3-demo-chat-reply.log
engine; sleep 2; adb exec-out screencap -p > $S/4-engine-after-reply.png; adb shell pkill mapkit
