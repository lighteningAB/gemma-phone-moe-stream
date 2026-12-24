#!/bin/bash
# set dense_device $1 (and model path $2), press load, wait for the load line
adb logcat -c
adb shell am start -n dev.moeflash.engine/.MainActivity --es action set --es dense_device $1 --es model_path $2 >/dev/null 2>&1; sleep 2
adb shell am start -n dev.moeflash.engine/.MainActivity --es action load >/dev/null 2>&1
for i in $(seq 1 60); do adb logcat -d -s 'MoeEngine:*' | grep -qE 'model loaded in|load failed|rror' && break; sleep 2; done
sleep 1
adb logcat -d -s 'MoeEngine:*' 'moeflash-jni:*' 'llama:*' | grep -vE 'control-looking|is a normal token|DSP Hexagon version'
