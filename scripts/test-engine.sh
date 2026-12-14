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
#   2b. repacked experts (MOE_FLASH_REPACK, and a copy converted by tools/moe-repack) against stock with repack;
#       what a converted file must be refused for; moe-repack --undo restores the file,
#   2c. hits first (MOE_FLASH_HITS_FIRST=1, hf-* rows): no wait in the join, per-slot waits in the expert matmuls;
#       plain and converted experts, thread 0 sleeping at once (SPIN_US=0) or only spinning (-1); with
#       MOE_FLASH_REPACK=1 it must fall back to the blocking join,
#   2d. GPU staging on the host test device (MOE_FLASH_GPU_STAGE=host, gs-* rows), one and two staging sets,
# Run scripts/apply-patches.sh first. Env: E2E=0 skips steps 2-3; GPU=1 adds step 3; MODEL overrides the model.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build/host-cpu"
[ -f "$BUILD/build.ninja" ] || METAL=OFF "$ROOT/scripts/build-host.sh"
cmake --build "$BUILD" -j "${JOBS:-$(sysctl -n hw.ncpu)}" --target test-moe-flash-remap llama-completion
"$BUILD/bin/test-moe-flash-remap" "$BUILD/test-moe-flash-remap.bin" 2> "$BUILD/test-moe-flash-remap.log"
# again with 4 KiB read chunks, so each expert is read as several pieces on several threads
MOE_FLASH_CHUNK_KIB=4 "$BUILD/bin/test-moe-flash-remap" "$BUILD/test-moe-flash-remap.bin" 2> "$BUILD/test-moe-flash-remap.log"
# hits first: one-row steps do not wait in the join; again with small chunks, and with thread 0 sleeping at once
MOE_FLASH_HITS_FIRST=1 "$BUILD/bin/test-moe-flash-remap" "$BUILD/test-moe-flash-remap.bin" 2> "$BUILD/test-moe-flash-remap.log"
MOE_FLASH_HITS_FIRST=1 MOE_FLASH_HITS_FIRST_SPIN_US=0 MOE_FLASH_CHUNK_KIB=4 "$BUILD/bin/test-moe-flash-remap" "$BUILD/test-moe-flash-remap.bin" 2> "$BUILD/test-moe-flash-remap.log"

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
    "$(grep -E 'metric: (hit_rate_decode|staged_ubatches|io_wall_ms|join_wait_ms|hf_joins|hf_waits)=' "$OUT/$name.err" | sed 's/metric: //' | tr '\n' ' ')"
}
hf_on() { # name, 1 = the run must have skipped joins, 0 = it must have fallen back to the blocking join
  local n; n="$(sed -n 's/^metric: hf_joins=//p' "$OUT/$1.err")"
  if [ "$2" = 1 ] && [ "${n:-0}" -gt 0 ]; then return; fi
  if [ "$2" = 0 ] && [ "${n:-0}" = 0 ]; then return; fi
  echo "$1: hf_joins=${n:-none}, expected $([ "$2" = 1 ] && echo '> 0' || echo 0)" >&2; fail=1
}
refused() { # name, text the error must contain, command that must fail
  local name="$1" want="$2"; shift 2
  if "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"; then r="NOT REFUSED"; fail=1
  elif grep -q "$want" "$OUT/$name.err"; then r=refused; else r="WRONG ERROR"; fail=1; fi
  printf '%-14s %s\n' "$name" "$r"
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
# hits first: decode (and the row-by-row prompt of -ub 1) starts the expert matmuls without waiting for the reads
export MOE_FLASH_HITS_FIRST=1
run hf-pool-io1 stock     --moe-flash-mib 64 --moe-flash-io-threads 1
run hf-direct   stock     --moe-flash-mib 64 --moe-flash-direct --moe-flash-policy lfu
run hf-ub1      stock-ub1 --moe-flash-mib 64 -ub 1
run hf-no-ovl   stock     --moe-flash-mib 64 --moe-flash-no-overlap
MOE_FLASH_HITS_FIRST_SPIN_US=0  run hf-sleep stock --moe-flash-mib 64 --moe-flash-direct --moe-flash-policy lfu
MOE_FLASH_HITS_FIRST_SPIN_US=-1 run hf-spin  stock --moe-flash-mib 64 --moe-flash-direct --moe-flash-policy lfu
run hf-conc     stock     --moe-flash-mib 64 --moe-flash-concurrent
unset MOE_FLASH_HITS_FIRST
for n in hf-pool-io1 hf-direct hf-ub1 hf-no-ovl hf-sleep hf-spin; do hf_on $n 1; done
hf_on hf-conc 0
# GPU staging with the host test device (MOE_FLASH_GPU_STAGE=host, gs-* rows): the graph layout, ops and fills of
# the OpenCL staging path on staging tensors in host memory. Prompt batches take the router's own top-k ids and a
# join nothing reads (one set), or one op per layer with whole-layer fills one layer ahead (two sets).
gs_on() { # name, expected staging sets: the run must have filled staging sets
  local n k; n="$(sed -n 's/^metric: gpu_fills=//p' "$OUT/$1.err")"; k="$(sed -n 's/^metric: gpu_stage_sets=//p' "$OUT/$1.err")"
  if [ "${n:-0}" -gt 0 ] && [ "${k:-0}" = "$2" ]; then return; fi
  echo "$1: gpu_fills=${n:-none} gpu_stage_sets=${k:-none}, expected > 0 and $2" >&2; fail=1
}
export MOE_FLASH_GPU_STAGE=host
run gs-pool     stock     --moe-flash-mib 64
run gs-direct   stock     --moe-flash-mib 64 --moe-flash-direct --moe-flash-policy lfu
run gs-no-ovl   stock     --moe-flash-mib 64 --moe-flash-no-overlap
run gs-ub1      stock-ub1 --moe-flash-mib 64 -ub 1
MOE_FLASH_GPU_STAGE_FULL=1 run gs-full stock --moe-flash-mib 64 --moe-flash-io-threads 1
MOE_FLASH_HITS_FIRST=1 MOE_FLASH_LOOKAHEAD=2 run gs-hf-la stock --moe-flash-mib 64 --moe-flash-direct
export MOE_FLASH_GPU_STAGE_SETS=2
run gs2-pool    stock     --moe-flash-mib 64
run gs2-direct  stock     --moe-flash-mib 64 --moe-flash-direct --moe-flash-io-threads 1
run gs2-no-ovl  stock     --moe-flash-mib 64 --moe-flash-no-overlap
MOE_FLASH_HITS_FIRST=1 run gs2-hf stock --moe-flash-mib 64 --moe-flash-direct
unset MOE_FLASH_GPU_STAGE_SETS
refused gs-conc 'cannot be combined' "$BUILD/bin/llama-completion" "${COMMON[@]}" --moe-flash-mib 64 --moe-flash-concurrent
unset MOE_FLASH_GPU_STAGE
for n in gs-pool gs-direct gs-no-ovl gs-full gs-hf-la; do gs_on $n 1; done
for n in gs2-pool gs2-direct gs2-no-ovl gs2-hf; do gs_on $n 2; done
grep -q 'metric: gpu_fills_ahead=[1-9]' "$OUT/gs2-pool.err" || { echo "gs2-pool: no fill was started one layer ahead" >&2; fail=1; }
if grep -q '^metric: gpu_fills=' "$OUT/pool-io4.err"; then echo "pool-io4: GPU staging is on without the flag" >&2; fail=1; fi
# repacked experts: stock WITH repack is the reference (the engine then runs the same kernels on the same layout).
#   rp-*: MOE_FLASH_REPACK=1, experts repacked after each read
#   pp-*: a copy of the model converted in place by tools/moe-repack (the engine sees the file's layout key)
# then: what must be refused, and moe-repack --undo must give back the original file byte for byte
COMMON=("${COMMON[@]:0:${#COMMON[@]}-1}") # drop --no-repack
"$BUILD/bin/llama-completion" "${COMMON[@]}" > "$OUT/stock-rp.txt" 2> "$OUT/stock-rp.err"
"$BUILD/bin/llama-completion" "${COMMON[@]}" -ub 1 > "$OUT/stock-rp-ub1.txt" 2> "$OUT/stock-rp-ub1.err"
cmake --build "$BUILD" -j "${JOBS:-$(sysctl -n hw.ncpu)}" --target moe-repack
cp "$MODEL" "$OUT/prepacked.gguf"
"$BUILD/bin/moe-repack" "$OUT/prepacked.gguf" | grep -E 'state:|metric:' | tr '\n' ' '; echo
export MOE_FLASH_REPACK=1
run rp-pool    stock-rp     --moe-flash-mib 64
run rp-direct  stock-rp     --moe-flash-mib 64 --moe-flash-direct --moe-flash-policy lfu
run rp-ub1     stock-rp-ub1 --moe-flash-mib 64 -ub 1
MOE_FLASH_HITS_FIRST=1 run hf-rp stock-rp --moe-flash-mib 64 --moe-flash-direct --moe-flash-policy lfu
hf_on hf-rp 0 # repack after read: blocking join
unset MOE_FLASH_REPACK
COMMON[1]="$OUT/prepacked.gguf"
run pp-pool    stock-rp     --moe-flash-mib 64
run pp-direct  stock-rp     --moe-flash-mib 64 --moe-flash-direct --moe-flash-policy lfu
run pp-big     stock-rp     --moe-flash-mib 1024
run pp-ub1     stock-rp-ub1 --moe-flash-mib 64 -ub 1
export MOE_FLASH_HITS_FIRST=1 # converted experts: the repacked kernels' matmul
run hf-pp-direct stock-rp     --moe-flash-mib 64 --moe-flash-direct --moe-flash-policy lfu
run hf-pp-io1    stock-rp     --moe-flash-mib 64 --moe-flash-io-threads 1
run hf-pp-ub1    stock-rp-ub1 --moe-flash-mib 64 -ub 1
unset MOE_FLASH_HITS_FIRST
for n in hf-pp-direct hf-pp-io1 hf-pp-ub1; do hf_on $n 1; done
grep -q 'metric: file_prepacked=1' "$OUT/pp-pool.err" || { echo "pp-pool: the engine did not see the layout key" >&2; fail=1; }
refused pp-stock   'stores its experts repacked' "$BUILD/bin/llama-completion" "${COMMON[@]}"
refused pp-no-pool 'stores its experts repacked' "$BUILD/bin/llama-completion" "${COMMON[@]}" --moe-flash
refused pp-twice   'already converted'           "$BUILD/bin/moe-repack" "$OUT/prepacked.gguf"
refused undo-plain 'nothing to undo'             "$BUILD/bin/moe-repack" --undo "$MODEL"
# a file made for another layout: same key, another hash (same length, so only those bytes differ)
python3 - "$OUT/prepacked.gguf" "$OUT/other-layout.gguf" <<'PY'
import re, sys
d = open(sys.argv[1], "rb").read()
m = re.search(rb"moe_flash\.expert_layout.{12}q4_0:([0-9a-f]{16})", d[:64 << 20], re.S)
open(sys.argv[2], "wb").write(d[:m.start(1)] + b"0123456789abcdef" + d[m.end(1):])
PY
COMMON[1]="$OUT/other-layout.gguf"
refused pp-other   'this CPU needs'              "$BUILD/bin/llama-completion" "${COMMON[@]}" --moe-flash-mib 64
refused undo-other "another CPU's layout"        "$BUILD/bin/moe-repack" --undo "$OUT/other-layout.gguf"
"$BUILD/bin/moe-repack" --undo "$OUT/prepacked.gguf" > /dev/null
if cmp -s "$MODEL" "$OUT/prepacked.gguf"; then echo "undo           identical to the original file"; else echo "undo           DIFFERS from the original file"; fail=1; fi
COMMON[1]="$MODEL"
COMMON+=(--no-repack)
rm -f "$OUT/prepacked.gguf" "$OUT/other-layout.gguf"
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
