#!/usr/bin/env bash
# Build and run the engine's tests against the CPU-only host build (build/host-cpu):
#   1. the slot remap unit test (tests/test-remap.cpp), with the default and with 4 KiB read chunks,
#   2. end to end on the small Granite MoE: greedy output of stock --no-repack must be
#      byte-identical to --moe-flash with and without a pool, 1 and 4 I/O threads, direct
#      reads, LFU, default ubatch (prompt on the staging copy) and -ub 1 (prompt on the pool).
# Run scripts/apply-patches.sh first. Env: E2E=0 skips step 2; MODEL overrides the model.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build/host-cpu"
[ -f "$BUILD/build.ninja" ] || METAL=OFF "$ROOT/scripts/build-host.sh"
cmake --build "$BUILD" -j "${JOBS:-$(sysctl -n hw.ncpu)}" --target test-moe-flash-remap llama-completion
"$BUILD/bin/test-moe-flash-remap" "$BUILD/test-moe-flash-remap.bin" 2> "$BUILD/test-moe-flash-remap.log"
# again with 4 KiB read chunks, so each expert is read as several pieces on several threads
MOE_FLASH_CHUNK_KIB=4 "$BUILD/bin/test-moe-flash-remap" "$BUILD/test-moe-flash-remap.bin" 2> "$BUILD/test-moe-flash-remap.log"

[ "${E2E:-1}" = 1 ] || exit 0
MODEL="${MODEL:-$ROOT/models/granite-3.1-1b-a400m/granite-3.1-1b-a400m-instruct-Q4_0.gguf}"
OUT="$BUILD/e2e"
mkdir -p "$OUT"
COMMON=(-m "$MODEL" -f "$ROOT/bench/prompts/prose.txt" -n 96 -c 2048 -t 8 --temp 0 --seed 1 -no-cnv --no-display-prompt --no-repack)
"$BUILD/bin/llama-completion" "${COMMON[@]}" > "$OUT/stock.txt" 2> "$OUT/stock.err"
"$BUILD/bin/llama-completion" "${COMMON[@]}" -ub 1 > "$OUT/stock-ub1.txt" 2> "$OUT/stock-ub1.err"
[ -s "$OUT/stock.txt" ] || { echo "stock run produced no output, see $OUT/stock.err" >&2; exit 1; }
fail=0
run() {
  local name="$1" ref="$2"; shift 2
  "$BUILD/bin/llama-completion" "${COMMON[@]}" "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"
  if cmp -s "$OUT/$ref.txt" "$OUT/$name.txt"; then r=identical; else r=DIFFERS; fail=1; fi
  printf '%-14s %-9s %s | %s\n' "$name" "$r" "$*" \
    "$(grep -E 'metric: (hit_rate_decode|staged_ubatches|io_wall_ms|join_wait_ms)=' "$OUT/$name.err" | sed 's/metric: //' | tr '\n' ' ')"
}
# a smaller ubatch changes the prompt's numerics, so -ub 1 is compared with stock -ub 1
run no-pool    stock     --moe-flash
run pool-io1   stock     --moe-flash-mib 64 --moe-flash-io-threads 1
run pool-io4   stock     --moe-flash-mib 64 --moe-flash-io-threads 4
run direct-lfu stock     --moe-flash-mib 64 --moe-flash-direct --moe-flash-policy lfu
run pool-big   stock     --moe-flash-mib 1024
run pool-ub1   stock-ub1 --moe-flash-mib 64 -ub 1
[ "$fail" = 0 ] && echo "E2E PASS" || { echo "E2E FAIL" >&2; exit 1; }
