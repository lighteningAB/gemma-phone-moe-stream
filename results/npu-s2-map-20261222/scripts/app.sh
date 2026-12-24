# app steps for the memory, pressure and speed scripts; source after setting APKS (folder with base.apk, new.apk, chat.apk)
source "$(dirname "$0")/common.sh"
APKS=${APKS:?folder with base.apk new.apk chat.apk}
mark() { adb shell log -t MAPTEST "$*"; }
# install BUILD: engine, then the chat app (it loses its bind permission when the engine is replaced)
install() { adb install -r $APKS/$1.apk > /dev/null && adb install -r $APKS/chat.apk > /dev/null; echo "installed $1: $(adb shell 'sha256sum $(pm path dev.moeflash.engine | sed s/package://)' | cut -c1-12) (file $(shasum -a 256 $APKS/$1.apk | cut -c1-12))"; adb shell input keyevent KEYCODE_WAKEUP; }
# load NAME [MODEL_PATH] : mark, Load, wait for the end
load() { engine --es action set --es model_path "${2-$M}"; sleep 1; mark "begin $1"; adb logcat -b main -c; engine --es action load; waitlog 'model loaded in|control failed|memory guard' 120; sleep 1; mark "end $1"
  adb logcat -d -s 'MoeEngine:*' | grep -E 'model loaded in|NPU check P|NPU check F|control failed|memory guard|does not fit|no verdict' | cut -d: -f4- | cut -c1-420; }
unload() { engine --es action unload; sleep 3; }
# chat NAME PROMPT_FILE MAX_TOKENS : raw prompt through demo-chat, greedy, fresh conversation
chat() { mark "begin $1"; adb logcat -b main -c; adb shell am start -n $CHAT --es prompt_b64 "$(base64 < $2 | tr -d '\n')" --ez raw true --ez reset true --ei max_tokens $3 --ef temperature 0 --es tag $1 > /dev/null; }
chatwait() { waitlog "\[$1\] token_ms=" ${2:-240}; mark "end $1"; adb logcat -d -s 'MoeEngine:*' 'MoeDemo:*' | grep -E 'job [0-9]+ (done|failed)|\] error' | cut -d: -f4- | cut -c1-420; }
adj() { echo "adj [$1]: engine=$(adb shell 'cat /proc/$(pidof dev.moeflash.engine)/oom_score_adj') front=$(adb shell dumpsys window | grep mCurrentFocus | grep -oE '[a-z.]+/[A-Za-z.]+' | head -1)"; }
smaps() { adb shell 'run-as dev.moeflash.engine cat /proc/$(pidof dev.moeflash.engine)/smaps' | awk '/gemma-4-.*gguf/{f=1; print "model mapping", $1, "file offset", $3} f&&/^(Size|Rss|Referenced):/{print "   ",$1,int($2/1024),"MiB"} /^VmFlags/{f=0}'; }
startlog() { adb logcat -b all -c; adb logcat -b all -v epoch > "$R/logs/$1.logcat" & LCPID=$!; }
stoplog() { sleep 1; kill $LCPID; grep -E 'MoeEngine|MoeDemo|MAPTEST|moeflash-native: moeflash|load_mode|model buffer size|killinfo|am_proc_died|am_kill|am_low_memory|lowmemorykiller: Kill|lmkd *: Kill|am_proc_start.*moeflash|start proc.*moeflash' "$R/logs/$1.logcat" | grep -vE 'is a normal token|control-looking' > "$R/logs/$1.log"; gzip -f "$R/logs/$1.logcat"; }
