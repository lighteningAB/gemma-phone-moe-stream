#!/usr/bin/env bash
# Build and run the engine's tests against the CPU-only host build (build/host-cpu):
#   1. the slot remap unit test (tests/test-remap.cpp), with the default and with 4 KiB read chunks,
#   2. end to end on the small Granite MoE: greedy output of stock --no-repack must be
#      byte-identical to --moe-flash with and without a pool, 1 and 4 I/O threads, direct
#      reads, LFU, default ubatch (prompt on the staging copy) and -ub 1 (prompt on the pool),
#   3. GPU=1 only: the same on the Metal build (build/host), core on the GPU. Reference: stock with the
#      same -ngl and the experts on the CPU (-ot exps=CPU), which is where the engine runs them; output
#      text and routing trace (--moe-trace: expert ids and fp32 router weights) must be byte-identical.
#      Stock GPU with the experts on the GPU differs from that in the last bits (docs/design.md, M5).
# Run scripts/apply-patches.sh first. Env: E2E=0 skips steps 2-3; GPU=1 adds step 3; MODEL overrides the model.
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
run no-overlap stock     --moe-flash-mib 64 --moe-flash-no-overlap
run concurrent stock     --moe-flash-mib 64 --moe-flash-concurrent
[ "$fail" = 0 ] && echo "E2E PASS" || { echo "E2E FAIL" >&2; exit 1; }

[ "${GPU:-0}" = 1 ] || exit 0
GBUILD="$ROOT/build/host"
[ -f "$GBUILD/build.ninja" ] || "$ROOT/scripts/build-host.sh"
cmake --build "$GBUILD" -j "${JOBS:-$(sysctl -n hw.ncpu)}" --target llama-completion
OUT="$GBUILD/e2e"
mkdir -p "$OUT"
grun() {
  local name="$1"; shift
  "$GBUILD/bin/llama-completion" "${COMMON[@]}" --moe-trace "$OUT/$name.trace" "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"
  [ -s "$OUT/$name.txt" ] || { echo "$name produced no output, see $OUT/$name.err" >&2; exit 1; }
}
gcheck() {
  local name="$1" ref="$2"; shift 2
  grun "$name" "$@"
  if cmp -s "$OUT/$ref.txt" "$OUT/$name.txt" && cmp -s "$OUT/$ref.trace" "$OUT/$name.trace"; then r=identical; else r=DIFFERS; fail=1; fi
  printf '%-14s %-9s vs %-14s %s\n' "$name" "$r" "$ref" "$*"
}
# -ngl 12 puts half of Granite's 24 layers on the GPU; Metal offloads big-batch matmuls with CPU
# weights to the GPU (op offload), so the prompt is checked with and without it
grun stock-gpu      -ngl 99 -ot exps=CPU
grun stock-gpu-off  -ngl 99 -ot exps=CPU --no-op-offload
grun stock-gpu-ub1  -ngl 99 -ot exps=CPU -ub 1
grun stock-gpu-l12  -ngl 12 -ot exps=CPU
gcheck gpu-pool      stock-gpu     -ngl 99 --moe-flash-mib 64
gcheck gpu-pool-io1  stock-gpu     -ngl 99 --moe-flash-mib 64 --moe-flash-io-threads 1
gcheck gpu-no-ovl    stock-gpu     -ngl 99 --moe-flash-mib 64 --moe-flash-no-overlap
gcheck gpu-conc      stock-gpu     -ngl 99 --moe-flash-mib 64 --moe-flash-concurrent
gcheck gpu-big       stock-gpu     -ngl 99 --moe-flash-mib 1024
gcheck gpu-pool-off  stock-gpu-off -ngl 99 --moe-flash-mib 64 --no-op-offload
gcheck gpu-pool-ub1  stock-gpu-ub1 -ngl 99 --moe-flash-mib 64 -ub 1
gcheck gpu-pool-l12  stock-gpu-l12 -ngl 12 --moe-flash-mib 64
[ "$fail" = 0 ] && echo "GPU E2E PASS" || { echo "GPU E2E FAIL" >&2; exit 1; }
