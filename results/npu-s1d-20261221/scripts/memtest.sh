#!/bin/bash
# usage: memtest.sh GIB   -- 12 GB tier simulation: hold GIB GiB in another process, Auto + cleared check, Load (CPU step then NPU check), then a 256-token reply.
# Records MemAvailable before / during / after, engine peak RSS, lmkd/kill lines, the app's memory guard lines. Output in mem/GIBg-*
cd "$(dirname "$0")/.."; source scripts/common.sh
G=$1; D=/data/local/tmp/gemma/npu-s1d; T=mem/${G}g
am_engine --es action set --es dense_device auto --es model_path $MODEL
am_engine --es action unload; sleep 5
am_engine --es npu_check clear; sleep 3
adb shell "pkill memfill; pkill -f \"[s]ampler.sh\"" 2>/dev/null; sleep 1
cool > /dev/null
echo "before filler: MemAvailable $(adb shell awk "'/MemAvailable/{print \$2}'" /proc/meminfo) kB" | tee $T-summary.txt
adb push scripts/sampler.sh $D/ > /dev/null
adb shell "cd $D && setsid sh sampler.sh $D/mem-${G}g-sampler.log < /dev/null > /dev/null 2>&1 &" < /dev/null &
sleep 3
# $T-logcat.txt is the phone's full system log (other apps, network, accounts): keep it local, commit only filtered lines
adb logcat -b all -c; adb logcat -b all -v threadtime > $T-logcat.txt &
LC=$!
adb shell "cd $D && setsid ./memfill $((G*1024)) < /dev/null > $D/mem-${G}g-filler.out 2>&1 &" < /dev/null &
sleep 25
adb shell cat $D/mem-${G}g-filler.out | tee -a $T-summary.txt
echo "with filler, before load: MemAvailable $(adb shell awk "'/MemAvailable/{print \$2}'" /proc/meminfo) kB" | tee -a $T-summary.txt
adb logcat -b main -c
am_engine --es action load
waitlog 'model loaded in|load failed|memory guard|control failed' 300; sleep 3
echo "--- after load: $(adb shell awk "'/MemAvailable/{print \$2}'" /proc/meminfo) kB" | tee -a $T-summary.txt
adb logcat -d -s 'MoeEngine:*' 'moeflash-jni:*' | grep -E 'NPU check|model loaded|memory guard|neural chip|failed' | cut -c1-330 | tee -a $T-summary.txt
# 256-token reply through the engine service (job log has rss/peak/memavail)
chat() { adb shell am start -n $CHAT --es prompt_b64 "$(base64 < ../../bench/prompts/q-tides.txt | tr -d '\n')" --ez raw true --ez reset true --ei max_tokens 256 --ef temperature 0 --es tag mem$G > /dev/null; }
adb logcat -b main -c
chat; waitlog 'job [0-9]+ done|job [0-9]+ failed|memory guard' 300; sleep 3
adb logcat -d -s 'MoeEngine:*' | grep -E 'job [0-9]+ (done|failed)|memory guard' | tail -3 | cut -c1-400 | tee -a $T-summary.txt
echo "--- after reply: $(adb shell awk "'/MemAvailable/{print \$2}'" /proc/meminfo) kB" | tee -a $T-summary.txt
adb shell 'for p in $(pidof dev.moeflash.engine); do grep -E "VmHWM|VmRSS" /proc/$p/status; done' | tee -a $T-summary.txt
sleep 5
kill $LC 2>/dev/null
adb shell "pkill memfill; sleep 3; pkill -f \"[s]ampler.sh\"; true"
sleep 4
echo "after filler killed: MemAvailable $(adb shell awk "'/MemAvailable/{print \$2}'" /proc/meminfo) kB" | tee -a $T-summary.txt
adb pull $D/mem-${G}g-sampler.log $T-sampler.log > /dev/null
adb shell cat $D/mem-${G}g-filler.out > $T-filler.out
echo "kill lines in logcat:" | tee -a $T-summary.txt
grep -iE 'lmkd|lowmemorykiller|Killing|am_kill|am_proc_died|oom_adj|Out of memory|sigkill' $T-logcat.txt | grep -v 'Tombstone\|NtMemory' | head -40 | tee -a $T-summary.txt
echo "min MemAvailable in sampler: $(awk '{split($2,a,"=");print a[2]}' $T-sampler.log | sort -n | head -1) kB" | tee -a $T-summary.txt
echo "dead pids in sampler: $(grep -c 'engine_pid=DEAD' $T-sampler.log) engine, $(grep -c 'memfill_pid=DEAD' $T-sampler.log) memfill samples" | tee -a $T-summary.txt
