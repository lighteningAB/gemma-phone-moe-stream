#!/bin/bash
# fd targets of the engine process that belong to FastRPC / the DSP
P=$(adb shell pidof dev.moeflash.engine)
echo "fds of pid $P matching fastrpc|adsprpc|cdsp|dsp: $(adb shell "run-as dev.moeflash.engine ls -l /proc/$P/fd" 2>&1 | grep -ciE 'fastrpc|adsprpc|cdsp|dsp')"
adb shell "run-as dev.moeflash.engine ls -l /proc/$P/fd" 2>&1 | grep -iE 'fastrpc|adsprpc|cdsp|dsp' | awk '{print "  " $(NF-2), $(NF-1), $NF}'
