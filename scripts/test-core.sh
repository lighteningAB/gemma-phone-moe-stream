#!/usr/bin/env bash
# The service's native core (android/engine-service/src/main/cpp: moeflash-core + moeflash-core-test) built for the
# Mac against the patched llama.cpp (no OpenCL; the GPU prompt path runs on the engine's host test device), and
# checked on the small Granite MoE:
#   1. moeflash_plan_reuse unit test (--selftest-plan),
#   2. in-place trimming: job A = a chat, job B = the same chat with the oldest exchange after the opener dropped and
#      one more exchange added (bench/prompts/trim/). B must cut the dropped run out of the context memory in place
#      and read only the tokens after the kept ones (--expect-trim), and its answer must equal a fresh read of B
#      (--fresh-last). Rows: 16-bit and 8-bit chat state (--kv-q8), CPU and GPU route (host test device).
#   3. the same with MOEFLASH_TRIM=0 (prefix reuse only, the behaviour before trimming) must fail --expect-trim.
# Run scripts/apply-patches.sh first. Env: MODEL (Granite GGUF; a worktree has no models/), BUILD (default
# build/core-mac), JOBS.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${BUILD:-$ROOT/build/core-mac}"
MODEL="${MODEL:-$ROOT/models/granite-3.1-1b-a400m/granite-3.1-1b-a400m-instruct-Q4_0.gguf}"
[ -f "$MODEL" ] || { echo "test-core: model not found: $MODEL (set MODEL=.../granite-3.1-1b-a400m-instruct-Q4_0.gguf)" >&2; exit 1; }
[ -f "$BUILD/build.ninja" ] || cmake -S "$ROOT/android/engine-service/src/main/cpp" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DMOEFLASH_OPENCL=OFF -DMOEFLASH_HEXAGON=OFF -DGGML_METAL=OFF > /dev/null
cmake --build "$BUILD" -j "${JOBS:-$(sysctl -n hw.ncpu)}" --target moeflash-core-test > /dev/null
T="$BUILD/moeflash-core-test"
OUT="$BUILD/test-core"
mkdir -p "$OUT"
"$T" --selftest-plan 2> "$OUT/plan.log" || { cat "$OUT/plan.log"; echo "test-core: plan unit test failed" >&2; exit 1; }
echo "plan unit test: $(grep -c ' ok$' "$OUT/plan.log") cases ok"

P="$ROOT/bench/prompts/trim"
COM=(-m "$MODEL" --pool 256 -k 8 -t 4 -c 8192 --msgs -f "$P/chat-a.msgs" --then "$P/chat-b.msgs" --cache --fresh-last --expect-trim -n 48)
HOST=(--gpu auto --stage host --test-zone 40 --test-min-tokens 16)
fail=0
row() { # name, expected exit code (0 = trimmed, 3 = not trimmed), args...
  local name="$1" want="$2"; shift 2
  set +e; "$T" "${COM[@]}" "$@" > "$OUT/$name.out" 2> "$OUT/$name.err"; local rc=$?; set -e
  local same; same="$(sed -n 's/^metric: fresh_same_ids=//p' "$OUT/$name.err")/$(sed -n 's/^metric: fresh_ids=//p' "$OUT/$name.err")"
  local r=ok
  if [ "$rc" != "$want" ]; then r="FAIL (exit $rc, want $want)"; fail=1; fi
  printf '%-12s %-24s read %s of %s, cut %s, answer = fresh read for %s ids | %s\n' "$name" "$r" \
    "$(sed -n 's/^metric: j1_svc_n_prompt_eval=//p' "$OUT/$name.err")" "$(sed -n 's/^metric: j1_n_prompt=//p' "$OUT/$name.err")" \
    "$(sed -n 's/^metric: j1_svc_cut=//p' "$OUT/$name.err")" "$same" "$*"
}
row f16-cpu 0 --gpu off
row q8-cpu  0 --gpu off --kv-q8
row f16-gpu 0 "${HOST[@]}"
row q8-gpu  0 "${HOST[@]}" --kv-q8
MOEFLASH_TRIM=0 row before 3 --gpu off

# sliding window (Gemma 4; Granite has none): job B replaces job A's long last message with a short one, so the kept
# prefix ends far before A's newest position and the sliding-window cache no longer holds the window B needs. The
# service must read B again in full; its answer must equal a fresh read. Env GEMMA: a Gemma 4 GGUF (E4B is enough).
if [ -n "${GEMMA:-}" ]; then
  set +e; "$T" -m "$GEMMA" --pool 0 -t 6 -c 8192 --msgs -f "$P/swa-a.msgs" --then "$P/swa-b.msgs" --cache --fresh-last -n 24 \
    > "$OUT/swa.out" 2> "$OUT/swa.err"; rc=$?; set -e
  same="$(sed -n 's/^metric: fresh_same_ids=//p' "$OUT/swa.err")"; ids="$(sed -n 's/^metric: fresh_ids=//p' "$OUT/swa.err")"
  if [ "$rc" = 0 ] && [ -n "$ids" ] && [ "$same" = "$ids" ] && grep -q 'sliding window needs' "$OUT/swa.err"; then r=ok; else r=FAIL; fail=1; fi
  printf '%-12s %-24s answer = fresh read for %s/%s ids (window check: %s)\n' swa "$r" "$same" "$ids" "$(grep -c 'sliding window needs' "$OUT/swa.err")"
else
  echo "swa          skipped (set GEMMA=<Gemma 4 GGUF> to run the sliding-window row)"
fi
exit $fail
