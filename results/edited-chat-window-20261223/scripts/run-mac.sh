#!/usr/bin/env bash
# All Mac runs of this folder. Usage, from anywhere: run-mac.sh build, then any of
#   e4b growing app jni allowance-e4b follow-up moe allowance-moe app-moe control-moe npu, then logs
# Env: E4B, MOE = paths of the E4B and the 26B GGUF. Needs scripts/apply-patches.sh done, and origin/main, origin/t3/chat-state-q8-trim
# and t3/npu-cpu-reads-npu-writes in the repository. One model runs at a time, on THREADS threads (default 4).
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"; ROOT="$(cd "$R/../.." && pwd)"; cd "$ROOT"
W=build/edited-chat; mkdir -p $W/out; W="$ROOT/$W"; C=android/engine-service/src/main/cpp; T="$ROOT/$C/moeflash-core-test.cpp"
DOCS=(bench/prompts/long-research.txt bench/prompts/chat-doc.txt bench/prompts/sk3-ferry-q.txt docs/notebook/0[1-7]-*.md docs/writeup.md docs/design.md docs/STATE.md)
PR14=origin/t3/chat-state-q8-trim; NPU=t3/npu-cpu-reads-npu-writes; TEXT=bench/prompts/long-research.txt
N=${THREADS:-4}; [ ! -f $W/max-threads ] || [ "$N" -le "$(cat $W/max-threads)" ] || N=$(cat $W/max-threads) # a limit that can be set while a chain of steps runs
# Power: starts only with a charger of 60 W or more, or above 60 % battery; the runs end at 27 %.
pct() { pmset -g batt | grep -oE '[0-9]+%' | head -1 | tr -d %; }
if [ "${1:-}" != logs ] && command -v pmset > /dev/null && [ -n "$(pct)" ]; then
  watt=$(pmset -g ac | sed -n 's/.*Wattage = \([0-9]*\)W.*/\1/p')
  [ "${watt:-0}" -ge 60 ] || [ "$(pct)" -gt 60 ] || { echo "not started: charger ${watt:-0} W (60 needed) and battery $(pct) % (more than 60 needed)"; exit 1; }
  ( while sleep 15; do [ "$(pct)" -gt 27 ] || { echo "battery at $(pct) %: runs ended"; kill $$; pkill -f "$W/"; break; }; done ) & GUARD=$!; disown # so that a plain `wait` does not wait for it
  trap 'kill $GUARD 2> /dev/null' EXIT
fi
src() { mkdir -p $W/$1; for f in moeflash-core.cpp moeflash-core.h; do git show $2:$C/$f > $W/$1/$f; done; }
variant() { python3 "$R/scripts/build-variant.py" $W/$1 $W/$2 $3; }
drv() { local n=$1; shift; local rc=0; $W/test-$n "$@" > $W/out/$OUT.out 2> $W/out/$OUT.err || rc=$?; echo "exit $rc" >> $W/out/$OUT.err; echo "$OUT: exit $rc"; }
case "${1:-}" in
build)
  cmake -S $C -B build/core-mac -G Ninja -DCMAKE_BUILD_TYPE=Release -DMOEFLASH_OPENCL=OFF -DMOEFLASH_HEXAGON=OFF -DGGML_METAL=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON > /dev/null
  cmake --build build/core-mac -j 4 --target moeflash-core-test | tail -1; cp build/core-mac/moeflash-core-test $W/test-fix
  src main origin/main; src npu-branch $NPU; git show $NPU:$C/moeflash-core-test.cpp > $W/npu-branch/moeflash-core-test.cpp; mkdir -p $W/fix; cp $C/moeflash-core.cpp $C/moeflash-core.h $W/fix/
  python3 - $W $C $PR14 $NPU origin/main <<'PY'
import os, re, subprocess, sys
W, C, pr14, npu, main = sys.argv[1:]
sh = lambda *a: subprocess.run(a, stdout=subprocess.PIPE, text=True).stdout
conf = re.compile(r"<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n", re.S)
def merged(branch, base="HEAD"):
    t = sh("git", "merge-tree", "--write-tree", branch, base).splitlines()[0]
    return {f: sh("git", "show", f"{t}:{C}/{f}") for f in ("moeflash-core.cpp", "moeflash-core.h", "moeflash-core-test.cpp")}
def put(name, files):
    os.makedirs(f"{W}/{name}", exist_ok=True)
    for f, s in files.items():
        assert "<<<<<<<" not in s, (name, f)
        open(f"{W}/{name}/{f}", "w").write(s)
def once(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)
def both(x): # keep both sides; git leaves the last "}" of two functions outside the conflict, so the first one needs its own
    return x[1] + ("}\n\n" if x[1].splitlines()[-1].startswith("    ") else "") + x[2]
# PR 14 on this main, and the same with this change: PR 14's own block, with this change's limit
m = merged(pr14, main); m["moeflash-core.cpp"] = conf.sub(both, m["moeflash-core.cpp"]); del m["moeflash-core-test.cpp"]; put("pr14", m)
m = merged(pr14); del m["moeflash-core-test.cpp"]
m["moeflash-core.cpp"] = once(conf.sub(lambda x: x[1] if "plan.n_prefix > 0" in x[1] else both(x), m["moeflash-core.cpp"]),
                              "const llama_pos lo = e->cached_pos[tail - 1] + 1 - n_swa;",
                              "llama_pos lo = e->cached_pos[tail - 1] + 2 - n_swa;\n                if (lo > 0) { lo += 4; }")
put("pr14-merged", m)
# two-copy branch: its side of every conflict, and with the check left to place_chat there
m = {f: conf.sub(lambda x: x[1], t) for f, t in merged(npu).items()}
put("npu-merged", {**m, "moeflash-core.cpp": once(m["moeflash-core.cpp"], "if (mem_ok && n_swa > 0) {", "if (mem_ok && n_swa > 0 && !e->split) {")})
PY
  for n in main pr14 pr14-merged; do variant $n test-$n $T; done
  for n in npu-branch npu-merged; do variant $n test-$n $W/$n/moeflash-core-test.cpp; done
  for n in main fix; do mkdir -p $W/g-$n; cp $W/$n/moeflash-core.* $W/g-$n/; variant g-$n grow-$n "$R/scripts/growing-chat.cpp"; done
  for n in main pr14 pr14-merged fix; do mkdir -p $W/a-$n; cp $W/$n/moeflash-core.{cpp,h} $W/a-$n/; variant a-$n app-$n "$R/scripts/app-request.cpp"; done
  mkdir -p $W/al; cp $W/fix/* $W/al/; variant al allowance "$R/scripts/allowance.cpp"
  J=$(java -XshowSettings:properties -version 2>&1 | sed -n 's/ *java.home = //p')
  for n in main fix; do mkdir -p $W/j-$n; cp $W/$n/moeflash-core.{cpp,h} $W/j-$n/
    EXTRA_CXX="-DO_DIRECT=0 -I$R/scripts/jni -I$J/include -I$J/include/darwin" EXTRA_LD=-dynamiclib variant j-$n libmoeflash_jni-$n.dylib "$ROOT/$C/moeflash_jni.cpp"; done
  javac -d $W/java "$R/scripts/jni/dev/moeflash/engine/NativeEngine.java" ;;
app) # new chat after a long one, as the app sends it
  for n in main fix; do $W/app-$n "$E4B" 0 $N cpu new $TEXT > $W/out/app-new-e4b-$n.out 2> $W/out/app-new-e4b-$n.err || true; done; tail -qn 1 $W/out/app-new-e4b-*.out ;;
jni) # the same through the service's JNI entry points
  for n in main fix; do java -cp $W/java dev.moeflash.engine.NativeEngine $W/libmoeflash_jni-$n.dylib "$E4B" $TEXT $N > $W/out/jni-$n.out 2>&1 || true; done; grep -hE "sliding window needs|RESPONSE" $W/out/jni-*.out ;;
allowance-e4b) $W/allowance "$E4B" 0 $N 64 "${DOCS[@]}" > $W/out/allowance-e4b.csv 2> $W/out/allowance-e4b.err || true; grep -E '^(summary|verdict)' $W/out/allowance-e4b.err ;;
allowance-moe) $W/allowance "$MOE" 2048 $N 64 "${DOCS[@]}" > $W/out/allowance-26b.csv 2> $W/out/allowance-26b.err || true; grep -E '^(summary|verdict)' $W/out/allowance-26b.err ;;
follow-up) # 26B, long first message read on the staged route, then a follow-up
  for n in ${VERSIONS:-pr14 main fix pr14-merged}; do $W/app-$n "$MOE" 2048 $N staged follow-up $TEXT > $W/out/follow-up-26b-$n${TAG:-}.out 2> $W/out/follow-up-26b-$n${TAG:-}.err || true; echo "== $n"; grep -E '^(long chat|follow-up):' $W/out/follow-up-26b-$n${TAG:-}.out | cut -c1-110; done ;;
control-moe) # how far a clean reply of the 26B is from a fresh read: main with no long chat before (nothing old in memory), and the fix after a long chat
  for n in main fix; do mkdir -p $W/c-$n; cp $W/$n/moeflash-core.{cpp,h} $W/c-$n/; [ -x $W/ctl-$n ] || variant c-$n ctl-$n "$R/scripts/app-request.cpp"; done
  ROUNDS=3 $W/ctl-main "$MOE" 2048 $N staged alone $TEXT > $W/out/control-26b-main-alone.out 2> $W/out/control-26b-main-alone.err || true
  ROUNDS=3 $W/ctl-fix "$MOE" 2048 $N staged new $TEXT > $W/out/control-26b-fix-after-long.out 2> $W/out/control-26b-fix-after-long.err || true
  for f in $W/out/control-26b-*.out; do echo "$(basename $f): gaps $(sed -n 's/.*worst gap //p' $f | tr '\n' ' ')"; done ;;
app-moe) for n in main fix; do $W/app-$n "$MOE" 2048 $N staged new $TEXT > $W/out/app-new-26b-$n.out 2> $W/out/app-new-26b-$n.err || true; done; tail -qn 1 $W/out/app-new-26b-*.out ;;
e4b)
  e() { OUT=e4b-$1 drv $1 -m "$E4B" --pool 0 -t $N -c 4096 -f $TEXT --edits -n 40; }
  e fix; e main; e pr14; e pr14-merged ;;
growing)
  for th in 0 1; do for n in main fix; do $W/grow-$n "$E4B" bench/prompts/q-tides.txt 0 $th $N > $W/out/growing-$n-$th.out 2> $W/out/growing-$n-$th.err || true; done
    cmp $W/out/growing-main-$th.out $W/out/growing-fix-$th.out && echo "thinking=$th: $(grep -c ^turn $W/out/growing-fix-$th.out) replies identical"; done ;;
moe)
  S=(--gpu auto --stage host --test-zone 40 --test-min-tokens 16)
  m() { OUT=26b-$2-$1 drv $1 -m "$MOE" --pool 2048 -t $N -c 8192 -f $TEXT --edits -n 24 "${@:3}"; }
  m fix staged "${S[@]}"; m main staged "${S[@]}"; m fix cpu --gpu off; m main cpu --gpu off ;;
npu)
  git show $NPU:results/npu-s2-map-20261222/prompts/p600.txt > $W/p600.txt
  for n in npu-branch npu-merged; do OUT=$n drv $n -m "$E4B" -t $N --device cpu+npu --host-npu -c 4096 --mode-test -f $W/p600.txt; done ;;
logs)
  mkdir -p "$R/logs/mac"
  for f in $W/out/e4b-*.err $W/out/26b-*.err $W/out/npu-*.err; do [ -f "$f" ] || continue
    grep -E '^(edits:|ok|FAIL|moeflash:|exit)|context memory|chunk [0-9]+ tokens|^metric: edits_failed' "$f" | sed "s#$HOME#~#g" > "$R/logs/mac/$(basename "$f" .err).txt"; done
  for f in $W/out/app-new-*.out $W/out/follow-up-*.out $W/out/control-*.out $W/out/jni-*.out; do [ -f "$f" ] || continue; { sed "s#$HOME#~#g" "$f"; grep "context memory: slid" "${f%.out}.err" 2> /dev/null || true; } > "$R/logs/mac/$(basename "$f" .out).txt"; done
  for f in $W/out/allowance-*.err; do [ -f "$f" ] || continue; grep -E '^(text|summary|verdict)' "$f" > "$R/logs/mac/$(basename "$f" .err).txt"; done
  for f in $W/out/growing-*.out; do cp "$f" "$R/logs/mac/$(basename "$f" .out).txt"; done
  ls "$R/logs/mac" ;;
*) sed -n 2,6p "$0"; exit 2 ;;
esac
