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
#   2e. the hybrid driver (tools/moe-hybrid, hy-* rows): the sequence state handed from a first context to a fresh
#       CPU context, CPU -> CPU and from a stage-only context (MOE_FLASH_STAGE_ONLY, no pool) on the host test device,
#   2f. the hybrid session (engine/moe-flash/moe-hybrid.h through llama-moe-session, hs-* rows), host staging device:
#       routing by chunk length / GPU temperature / memory, fallback to the CPU on an injected and on a real GPU-side
#       failure (first chunk and later chunks), three chunks in one process with decode between them (model G
#       reloaded, kept, preloaded), the off switch equal to llama-completion,
#   1c. the two-stage output head (tests/test-head.cpp): Q4_0 / Q3_K / Q2_K screens keep the exact top token and
#       logit on a synthetic Q6_K head; the screen cache is written, read back and rebuilt for another type,
#   1b. the session's routing policy (tests/test-hybrid-policy.cpp) and the expert file's integrity block
#       (moe-gpupack selftest: pack, stamp, check on a synthetic model and on damaged copies).
# Run scripts/apply-patches.sh first. Env: E2E=0 skips steps 2-3; GPU=1 adds step 3; MODEL overrides the model;
# BUILD overrides the build directory (default build/host-cpu; an existing CPU-only build of this tree).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${BUILD:-$ROOT/build/host-cpu}"
[ -f "$BUILD/build.ninja" ] || METAL=OFF "$ROOT/scripts/build-host.sh"
cmake --build "$BUILD" -j "${JOBS:-$(sysctl -n hw.ncpu)}" --target test-moe-flash-remap test-moe-flash-head llama-completion llama-moe-hybrid llama-moe-session test-moe-hybrid-policy moe-gpupack
"$BUILD/bin/test-moe-hybrid-policy"
"$BUILD/bin/test-moe-flash-head" "$BUILD/test-moe-flash-head.cache" 2> "$BUILD/test-moe-flash-head.log" | tail -1
mkdir -p "$BUILD/gpupack"
"$BUILD/bin/moe-gpupack" selftest "$BUILD/gpupack" > "$BUILD/gpupack/selftest.log" 2>&1 || { cat "$BUILD/gpupack/selftest.log"; echo "moe-gpupack selftest failed" >&2; exit 1; }
tail -1 "$BUILD/gpupack/selftest.log"
"$BUILD/bin/test-moe-flash-remap" "$BUILD/test-moe-flash-remap.bin" 2> "$BUILD/test-moe-flash-remap.log"
# again with 4 KiB read chunks, so each expert is read as several pieces on several threads
MOE_FLASH_CHUNK_KIB=4 "$BUILD/bin/test-moe-flash-remap" "$BUILD/test-moe-flash-remap.bin" 2> "$BUILD/test-moe-flash-remap.log"
# hits first: one-row steps do not wait in the join; again with small chunks, and with thread 0 sleeping at once
MOE_FLASH_HITS_FIRST=1 "$BUILD/bin/test-moe-flash-remap" "$BUILD/test-moe-flash-remap.bin" 2> "$BUILD/test-moe-flash-remap.log"
MOE_FLASH_HITS_FIRST=1 MOE_FLASH_HITS_FIRST_SPIN_US=0 MOE_FLASH_CHUNK_KIB=4 "$BUILD/bin/test-moe-flash-remap" "$BUILD/test-moe-flash-remap.bin" 2> "$BUILD/test-moe-flash-remap.log"
# staged steps through a staging ring of 1 and 2 slots (every slot reused within a step; the default 16 ran above)
# and through the whole-layer staging copy (0)
# at 1, 3, 4 and 8 compute threads (a race may show at one thread count only)
for t in 1 3 4 8; do
  for n in 1 2 0; do
    TEST_THREADS=$t MOE_FLASH_STAGE_RING=$n MOE_FLASH_CHUNK_KIB=4 "$BUILD/bin/test-moe-flash-remap" "$BUILD/test-moe-flash-remap.bin" 2> "$BUILD/test-moe-flash-remap.log"
  done
done

[ "${E2E:-1}" = 1 ] || exit 0
MODEL="${MODEL:-$ROOT/models/granite-3.1-1b-a400m/granite-3.1-1b-a400m-instruct-Q4_0.gguf}"
if [ ! -f "$MODEL" ]; then
  echo "test-engine: model file not found: $MODEL" >&2
  echo "  The end-to-end rows need the small Granite MoE (granite-3.1-1b-a400m-instruct-Q4_0.gguf)." >&2
  echo "  Set MODEL=/path/to/that.gguf (a worktree has no models/: point it at the main checkout's models/)," >&2
  echo "  or E2E=0 to run the unit tests only (they passed above)." >&2
  exit 1
fi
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
# staging ring (MOE_FLASH_STAGE_RING; default 16 slots, under Granite's 32 experts, so the rows above use it): prompt
# ubatches stream their experts through n slots per expert tensor; 0 = the whole-layer staging copy
ring_on() { # name, slots (0 = must be off)
  local n r; n="$(sed -n 's/^metric: stage_ring=//p' "$OUT/$1.err")"; r="$(sed -n 's/^metric: ring_reads=//p' "$OUT/$1.err")"
  if [ "$2" = 0 ] && [ -z "$n" ] && [ "${r:-0}" = 0 ]; then return; fi
  if [ "$2" != 0 ] && [ "${n:-0}" = "$2" ] && [ "${r:-0}" -gt 0 ]; then return; fi
  echo "$1: stage_ring=${n:-none} ring_reads=${r:-none}, expected $2 slots" >&2; fail=1
}
MOE_FLASH_STAGE_RING=0 run ring-off   stock --moe-flash-mib 64
MOE_FLASH_STAGE_RING=1 run ring-1     stock --moe-flash-mib 64
MOE_FLASH_STAGE_RING=3 run ring-3-io1 stock --moe-flash-mib 64 --moe-flash-io-threads 1 --moe-flash-direct --moe-flash-policy lfu
MOE_FLASH_STAGE_RING=2 MOE_FLASH_HITS_FIRST=1 run ring-2-hf stock --moe-flash-mib 64 --moe-flash-direct
MOE_FLASH_STAGE_RING=2 MOE_FLASH_JOIN_HELP=1 run ring-2-jh stock --moe-flash-mib 64
ring_on pool-io4 16; ring_on ring-off 0; ring_on ring-1 1; ring_on ring-3-io1 3; ring_on ring-2-hf 2; ring_on ring-2-jh 2
ring_on concurrent 0 # concurrent splits: the whole-layer copy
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
# Hybrid driver (llama-moe-hybrid): the first context reads the prompt but its last token(s) without logits, its
# sequence state goes into a fresh CPU context, which reads the rest and decodes. hy-off does the same batches in
# one context (the reference: reading the last token alone changes the numerics against llama-completion, so that
# is not the reference). Against it must be identical: the text, every sampled id and the top-5 logits of every
# generated token (printed with 6 decimals); the state read back from the second context must be the bytes that
# went in. hy-cpu: CPU -> CPU. hy-host*: first context stage-only on the host test device (no slot pool).
HB="$BUILD/bin/llama-moe-hybrid"
hy() { # name, reference, options
  local name="$1" ref="$2"; shift 2
  MOE_LOG_TOPK=96 "$HB" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-verify "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err" || { echo "$name: exit $?" >&2; fail=1; }
  grep -E '^moe_to(k|pk):' "$OUT/$name.err" > "$OUT/$name.tok" || true
  if [ -s "$OUT/$name.tok" ] && cmp -s "$OUT/$ref.txt" "$OUT/$name.txt" && cmp -s "$OUT/$ref.tok" "$OUT/$name.tok"; then r=identical; else r=DIFFERS; fail=1; fi
  printf '%-14s %-9s %s | %s\n' "$name" "$r" "$*" \
    "$(grep -E 'metric: (hyb_n_first|hyb_n_cpu_prompt_tokens|hyb_verify_bytes_differ|stage_only|gpu_fills)=' "$OUT/$name.err" | sed 's/metric: //' | tr '\n' ' ')"
}
hy_ok() { # name, 1 = the first context must have been stage-only with staging fills
  grep -q '^metric: hyb_verify_bytes_differ=0$' "$OUT/$1.err" || { echo "$1: the state read back differs from the state handed over" >&2; fail=1; }
  [ "$2" = 0 ] || { grep -q '^metric: stage_only=1$' "$OUT/$1.err" && grep -q '^metric: gpu_fills=[1-9]' "$OUT/$1.err"; } || { echo "$1: not stage-only or no staging fill" >&2; fail=1; }
}
hy hy-off      hy-off   --hybrid-prefill off
hy hy-cpu      hy-off   --hybrid-prefill cpu
MOE_FLASH_HITS_FIRST=1 MOE_FLASH_LOOKAHEAD=2 hy hy-cpu-hf hy-off --hybrid-prefill cpu --moe-flash-direct
hy hy-host     hy-off   --hybrid-prefill gpu --hybrid-stage host
hy hy-host-dir hy-off   --hybrid-prefill gpu --hybrid-stage host --moe-flash-direct --moe-flash-policy lfu
hy hy-host2    hy-off   --hybrid-prefill gpu --hybrid-stage host --hybrid-sets 2
MOE_FLASH_HITS_FIRST=1 MOE_FLASH_LOOKAHEAD=2 MOE_FLASH_HEAD_SCREEN=64 hy hy-host-dec hy-off --hybrid-prefill gpu --hybrid-stage host
# --hybrid-preload: the CPU model loads on a thread while the first phase runs
hy hy-cpu-pre  hy-off   --hybrid-prefill cpu --hybrid-preload
MOE_FLASH_HITS_FIRST=1 MOE_FLASH_LOOKAHEAD=2 MOE_FLASH_HEAD_SCREEN=64 hy hy-host-pre hy-off --hybrid-prefill gpu --hybrid-stage host --hybrid-preload
# first-phase ubatch of 37 rows on the 39-token prompt: 38 tokens would leave a 1-row ubatch, so the first phase
# takes 37 and the CPU context reads 2; and a first context with another ubatch size than the decode context
hy hy-off37    hy-off37 --hybrid-prefill off --hybrid-ub 37
hy hy-cpu37    hy-off37 --hybrid-prefill cpu --hybrid-ub 37
hy hy-host37   hy-off37 --hybrid-prefill gpu --hybrid-stage host --hybrid-ub 37
for n in hy-cpu hy-cpu-hf hy-cpu37 hy-cpu-pre; do hy_ok $n 0; done
for n in hy-host hy-host-dir hy-host2 hy-host-dec hy-host37 hy-host-pre; do hy_ok $n 1; done
grep -q '^metric: hyb_preload=1$' "$OUT/hy-host-pre.err" || { echo "hy-host-pre: the CPU model was not preloaded" >&2; fail=1; }
grep -q '^metric: hyb_n_cpu_prompt_tokens=2$' "$OUT/hy-host37.err" || { echo "hy-host37: expected 2 prompt tokens on the CPU context" >&2; fail=1; }
grep -q '^metric: gpu_stage_sets=2$' "$OUT/hy-host2.err" || { echo "hy-host2: not two staging sets" >&2; fail=1; }
# stage-only refuses what it has no path for: a 1-row graph (llama-completion's warm-up asks for logits), no staging file
refused so-1row    'stage only'                  env MOE_FLASH_GPU_STAGE=host MOE_FLASH_STAGE_ONLY=1 "$BUILD/bin/llama-completion" "${COMMON[@]}" --moe-flash-mib 64
refused so-nostage 'needs MOE_FLASH_GPU_STAGE'   env MOE_FLASH_STAGE_ONLY=1 "$BUILD/bin/llama-completion" "${COMMON[@]}" --moe-flash-mib 64
if grep -q 'stage_only' "$OUT/pool-io4.err"; then echo "pool-io4: stage-only is on without the flag" >&2; fail=1; fi
# the refusal is an error return of the decode call, not an uncaught exception (abort, exit code 134)
env MOE_FLASH_GPU_STAGE=host MOE_FLASH_STAGE_ONLY=1 "$BUILD/bin/llama-completion" "${COMMON[@]}" --moe-flash-mib 64 > /dev/null 2> "$OUT/so-1row-rc.err" && rc=0 || rc=$?
if [ "$rc" -ge 128 ] || grep -qi 'terminat\|abort' "$OUT/so-1row-rc.err"; then echo "so-1row: the process was killed by a signal (exit $rc), expected an error return" >&2; fail=1; else echo "so-1row        error return, exit $rc"; fi
# Hybrid session (llama-moe-session, hs-* rows): three chunks in one process (prompt, a turn, the prompt again), 96
# tokens generated after each. Reference hs-ref: GPU off, the CPU reading each chunk in the GPU route's batches
# (--hybrid-same-split). Against it must be identical: the text, every sampled id, the top-5 logits of every token.
# The GPU side is the host test device (stage-only context, no pool), so the rows test routing, hand-offs in both
# directions, the fallback and the bookkeeping; not the OpenCL kernels.
HS="$BUILD/bin/llama-moe-session"
T2="$ROOT/bench/prompts/prose-turn.txt"
hs() { # name, reference, options
  local name="$1" ref="$2"; shift 2
  MOE_LOG_TOPK=400 "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-then "$T2" --hybrid-then "$ROOT/bench/prompts/prose.txt" "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err" || { echo "$name: exit $?" >&2; fail=1; }
  grep -E '^moe_to(k|pk):' "$OUT/$name.err" > "$OUT/$name.tok" || true
  if [ -s "$OUT/$name.tok" ] && cmp -s "$OUT/$ref.txt" "$OUT/$name.txt" && cmp -s "$OUT/$ref.tok" "$OUT/$name.tok"; then r=identical; else r=DIFFERS; fail=1; fi
  printf '%-14s %-9s %s | %s\n' "$name" "$r" "$*" \
    "$(sed -n -E 's/^metric: hyb_(c[0-9]_route|n_gpu_loads|n_fallbacks)=/\1=/p' "$OUT/$name.err" | tr '\n' ' ')"
}
hs_is() { # name, routes of the three chunks ("gpu cpu cpu"), fallbacks, model G loads
  local got; got="$(sed -n -E 's/^metric: hyb_c[0-9]_route=//p' "$OUT/$1.err" | tr '\n' ' ' | sed 's/ $//')"
  got="$got / $(sed -n 's/^metric: hyb_n_fallbacks=//p' "$OUT/$1.err") / $(sed -n 's/^metric: hyb_n_gpu_loads=//p' "$OUT/$1.err")"
  [ "$got" = "$2 / $3 / $4" ] || { echo "$1: routes / fallbacks / model G loads = $got, expected $2 / $3 / $4" >&2; fail=1; }
}
hs_why() { # name, chunk, reason
  grep -q "^metric: hyb_c$2_why=$3\$" "$OUT/$1.err" || { echo "$1: chunk $2 reason is not $3" >&2; fail=1; }
}
# the Mac has no GPU zone in sysfs, and an unknown zone keeps every chunk on the CPU: GPU rows read a 30 C test zone
G=(--hybrid-stage host --hybrid-same-split --hybrid-test-zone 30)
hs hs-ref      hs-ref --hybrid-gpu off --hybrid-same-split
# the staging ring after decode (chunks 2 and 3): staged experts already in the pool are read there in place;
# the whole-layer copy (0) and a 1-slot ring must give the same ids and logits
MOE_FLASH_STAGE_RING=0 hs hs-ring0 hs-ref --hybrid-gpu off --hybrid-same-split
MOE_FLASH_STAGE_RING=1 hs hs-ring1 hs-ref --hybrid-gpu off --hybrid-same-split
grep -q '^metric: ring_pool=[1-9]' "$OUT/hs-ref.err" || { echo "hs-ref: no staged expert was read from the pool in place" >&2; fail=1; }
# all three chunks on the GPU side: model G reloaded per chunk, kept, loaded on a thread at start
hs hs-gpu      hs-ref "${G[@]}" --hybrid-gpu on --hybrid-min-tokens 2
hs hs-keep     hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-keep-g 1
hs hs-pre      hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-keep-g 1 --hybrid-preload
hs hs-direct   hs-ref "${G[@]}" --hybrid-min-tokens 2 --moe-flash-direct --moe-flash-policy lfu
hs hs-sets2    hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-sets 2
MOE_FLASH_HITS_FIRST=1 MOE_FLASH_LOOKAHEAD=2 MOE_FLASH_HEAD_SCREEN=64 hs hs-dec hs-ref "${G[@]}" --hybrid-min-tokens 2
# the environment's staging switches must not reach either context of a session
MOE_FLASH_GPU_STAGE=host MOE_FLASH_GPU_STAGE_SETS=2 MOE_FLASH_STAGE_ONLY=1 hs hs-env hs-ref --hybrid-stage host --hybrid-same-split --hybrid-min-tokens 2 --hybrid-test-zone 30
for n in hs-gpu hs-direct hs-sets2 hs-dec hs-env; do hs_is $n "gpu gpu gpu" 0 3; done
for n in hs-keep hs-pre; do hs_is $n "gpu gpu gpu" 0 1; done
grep -q '^metric: gpu_stage_sets=2$' "$OUT/hs-sets2.err" || { echo "hs-sets2: not two staging sets" >&2; fail=1; }
if grep -q '^metric: gpu_stage_sets=2$' "$OUT/hs-env.err"; then echo "hs-env: MOE_FLASH_GPU_STAGE_SETS reached a session context" >&2; fail=1; fi
# routing: by length (the prompt has 39 tokens, the turn 54, default threshold over 1,000), by GPU temperature, by memory
hs hs-auto     hs-ref "${G[@]}"
hs hs-len50    hs-ref "${G[@]}" --hybrid-min-tokens 50
hs hs-hot      hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-temp 60
hs hs-warm     hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-temp 47
hs hs-mem      hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-mem 3000000
hs_is hs-auto  "cpu cpu cpu" 0 0; hs_why hs-auto 0 short
hs_is hs-len50 "cpu gpu cpu" 0 1; hs_why hs-len50 0 short
hs_is hs-hot   "cpu cpu cpu" 0 0; hs_why hs-hot 0 hot
hs_is hs-warm  "gpu gpu gpu" 0 3
hs_is hs-mem   "cpu cpu cpu" 0 0; hs_why hs-mem 0 memory
# zone unknown (no test zone, no sysfs zone on the Mac): CPU, reason temp-unknown, one log line for the session;
# "on" refuses to start. (--hybrid-temp sets the fixed params value: a known zone, as in hs-hot / hs-warm.)
hs hs-tunk     hs-ref --hybrid-stage host --hybrid-same-split --hybrid-min-tokens 2
hs_is hs-tunk "cpu cpu cpu" 0 0; hs_why hs-tunk 0 temp-unknown; hs_why hs-tunk 2 temp-unknown
[ "$(grep -c 'moe-hybrid: GPU zone unknown' "$OUT/hs-tunk.err")" = 1 ] || { echo "hs-tunk: expected one temp unknown log line" >&2; fail=1; }
refused hs-on-tunk 'GPU zone unknown' "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-gpu on --hybrid-stage host
# a non-finite reading is unknown too (a gpu_temp_fn may return NaN as its error value): NaN at routing -> CPU
hs hs-tnan     hs-ref --hybrid-stage host --hybrid-same-split --hybrid-min-tokens 2 --hybrid-test-zone-seq nan
hs_is hs-tnan "cpu cpu cpu" 0 0; hs_why hs-tnan 0 temp-unknown; hs_why hs-tnan 2 temp-unknown
[ "$(grep -c 'moe-hybrid: GPU zone unknown' "$OUT/hs-tnan.err")" = 1 ] || { echo "hs-tnan: expected one temp unknown log line" >&2; fail=1; }
grep -q '^metric: hyb_c0_first_ubatch=512$' "$OUT/hs-warm.err" || { echo "hs-warm: 47 C did not select 512 rows" >&2; fail=1; }
# fallback: the GPU path fails at each step of the first chunk; at a later chunk (the conversation is restored from
# the state saved before the GPU was tried); for a real reason (the engine refuses GPU staging with
# --moe-flash-concurrent when the GPU context is made). One log line, exit 0, same tokens, GPU off afterwards.
hs hs-fail1    hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-fail 1
hs hs-fail2    hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-fail 2
hs hs-fail3    hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-fail 3
hs hs-fail4    hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-fail 4
hs hs-fail3c1  hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-fail 3 --hybrid-fail-chunk 1
hs hs-fail4c2  hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-fail 4 --hybrid-fail-chunk 2 --hybrid-keep-g 1
hs hs-real     hs-ref "${G[@]}" --hybrid-min-tokens 2 --moe-flash-concurrent
hs_is hs-fail1 "cpu cpu cpu" 1 0
for n in hs-fail2 hs-fail3 hs-fail4 hs-real; do hs_is $n "cpu cpu cpu" 1 1; done
hs_is hs-fail3c1 "gpu cpu cpu" 1 2
hs_is hs-fail4c2 "gpu gpu cpu" 1 1
for n in hs-fail1 hs-fail2 hs-fail3 hs-fail4 hs-fail3c1 hs-fail4c2 hs-real; do
  [ "$(grep -c 'moe-hybrid: GPU prompt path failed' "$OUT/$n.err")" = 1 ] || { echo "$n: expected one fallback log line" >&2; fail=1; }
done
grep -q 'cannot be combined' "$OUT/hs-real.err" || { echo "hs-real: the engine's refusal is not in the log" >&2; fail=1; }
# release_gpu() from a second thread in a loop (Android onTrimMemory) while the chunks run: same tokens, no crash.
# GPU side every chunk (model G freed by the other thread between chunks, or after a chunk when it came during one),
# and the GPU-less path. scripts/test-engine.sh does not build with a sanitizer; see the gate 5 notes for a TSan run.
hs hs-rel      hs-ref "${G[@]}" --hybrid-min-tokens 2 --hybrid-keep-g 1 --hybrid-test-release-us 200
hs hs-rel-off  hs-ref --hybrid-gpu off --hybrid-same-split --hybrid-test-release-us 200
hs_is hs-rel "gpu gpu gpu" 0 3
for n in hs-rel hs-rel-off; do grep -q '^metric: hyb_test_release_calls=[1-9]' "$OUT/$n.err" || { echo "$n: release_gpu() was not called" >&2; fail=1; }; done
# heat stop inside a GPU chunk: GPU ubatch of 8 rows (decode context -ub 8 too); the test temperature source reads
# 101 C from its 3rd call in each chunk (1 = routing, 2 = after ubatch 1, 3 = after ubatch 2), so every chunk reads
# 16 rows on the GPU and the rest on the decode context. Reference: GPU off, -ub 8, one pass (the same ubatches).
# hs-ub8: the same GPU ubatches without a stop against the CPU in the GPU route's split.
# --hybrid-heat-sample-ms 0: zone readings only at ubatch boundaries, so the test source's call numbers are fixed.
# --hybrid-heat-k 1: these rows test the stop on one reading; the default (2 readings within 1 s) is in hs-heatk2*
U8=(--hybrid-stage host --hybrid-min-tokens 2 --hybrid-ub 8 -ub 8 --hybrid-test-zone 30 --hybrid-heat-sample-ms 0 --hybrid-heat-k 1)
hs hs-ref8one  hs-ref8one --hybrid-gpu off -ub 8
hs hs-ref8     hs-ref8    --hybrid-gpu off -ub 8 --hybrid-same-split
hs hs-ub8      hs-ref8    "${U8[@]}" --hybrid-same-split
hs hs-heat     hs-ref8one "${U8[@]}" --hybrid-test-hot-call 3 --hybrid-test-hot-c 96
# the injected failure at the second GPU ubatch (the first one already changed the GPU context): restored, CPU
hs hs-fail3u8  hs-ref8    "${U8[@]}" --hybrid-same-split --hybrid-fail 3
hs_is hs-ub8  "gpu gpu gpu" 0 3
hs_is hs-fail3u8 "cpu cpu cpu" 1 1
hs_is hs-heat "gpu gpu gpu" 0 3
# every chunk stops at the 96 C reading (default limit 95 C) after 16 rows (the predictive rule is off by default: no learned rise)
[ "$(grep -c '^metric: hyb_c[0-9]_heat_stop=1$' "$OUT/hs-heat.err")" = 3 ] && [ "$(grep -c 'moe-hybrid: GPU zone 96.0 C >= 95.0 C after 16 of' "$OUT/hs-heat.err")" = 3 ] \
  && ! grep -q 'largest rise' "$OUT/hs-heat.err" \
  && grep -q '^metric: hyb_c0_n_first=16$' "$OUT/hs-heat.err" || { echo "hs-heat: expected a stop after 16 GPU rows x3, no predictive stop" >&2; fail=1; }
if grep -q '^metric: hyb_c[0-9]_heat_stop=1$' "$OUT/hs-ub8.err"; then echo "hs-ub8: heat stop without a hot reading" >&2; fail=1; fi
# a fixed zone (--hybrid-temp 40, the params' gpu_temp_c) decides the routing only: the stop still reads the real
# source (here the test source, 96 C from call 3) and stops after 16 rows x3. Before, it read 40 C and never stopped.
hs hs-fixed    hs-ref8one "${U8[@]}" --hybrid-temp 40 --hybrid-test-hot-call 3 --hybrid-test-hot-c 96
[ "$(grep -c 'moe-hybrid: GPU zone 96.0 C >= 95.0 C after 16 of' "$OUT/hs-fixed.err")" = 3 ] || { echo "hs-fixed: a fixed --hybrid-temp turned the heat stop off" >&2; fail=1; }
grep -q '^metric: hyb_c0_gpu_temp_c=40' "$OUT/hs-fixed.err" || { echo "hs-fixed: routing did not use the fixed 40 C" >&2; fail=1; }
# a lower limit (--hybrid-heat-stop 90): a 95 C reading stops the GPU part; a higher limit is refused
hs hs-heat90   hs-ref8one "${U8[@]}" --hybrid-test-hot-call 3 --hybrid-test-hot-c 95 --hybrid-heat-stop 90
[ "$(grep -c 'moe-hybrid: GPU zone 95.0 C >= 90.0 C after 16 of' "$OUT/hs-heat90.err")" = 3 ] || { echo "hs-heat90: expected a stop at 90 C after 16 GPU rows x3" >&2; fail=1; }
# predictive (--hybrid-heat-predict; off by default): 30 (routing), 60 after ubatch 1 (rise 30), 75 after ubatch 2:
# 75 + 30 >= 100 stops after 16 rows with no reading at the limit. hs-heatpred0: the same readings without the
# flag: no stop, same split. hs-heatrise: rises of 10 C up to 80 C (80 + 10 < 95) with the flag: no stop.
hs hs-heatpred hs-ref8one "${U8[@]}" --hybrid-test-zone-seq 30,60,75 --hybrid-heat-predict
hs hs-heatpred0 hs-ref8   "${U8[@]}" --hybrid-test-zone-seq 30,60,75 --hybrid-same-split
if grep -q '^metric: hyb_c[0-9]_heat_stop=1$' "$OUT/hs-heatpred0.err"; then echo "hs-heatpred0: predictive stop without the flag" >&2; fail=1; fi
hs hs-heatrise hs-ref8    "${U8[@]}" --hybrid-test-zone-seq 30,40,50,60,70,80 --hybrid-same-split --hybrid-heat-predict
[ "$(grep -c 'moe-hybrid: GPU zone 75.0 C + largest rise in one ubatch 30.0 C >= 95.0 C after 16 of' "$OUT/hs-heatpred.err")" = 3 ] \
  && [ "$(grep -c '^metric: hyb_c[0-9]_heat_pred=1$' "$OUT/hs-heatpred.err")" = 3 ] || { echo "hs-heatpred: expected a predictive stop after 16 rows x3" >&2; fail=1; }
if grep -q '^metric: hyb_c[0-9]_heat_stop=1$' "$OUT/hs-heatrise.err"; then echo "hs-heatrise: heat stop under the limit" >&2; fail=1; fi
# inside a ubatch: a reading at every CPU graph node of the GPU context (--hybrid-heat-sample-ms -1, about 870 per
# 8-row ubatch here); 101 C from call 2000 stops ubatch 3's graph through the abort callback, llama_decode removes
# its KV cells, and the decode context reads rows 16.. (ids = one pass from 0). Call 300 stops ubatch 1: 0 GPU rows.
hs hs-heatmid  hs-ref8one "${U8[@]}" --hybrid-heat-sample-ms -1 --hybrid-test-hot-call 2000
hs hs-heatmid0 hs-ref8one "${U8[@]}" --hybrid-heat-sample-ms -1 --hybrid-test-hot-call 300
grep -q 'moe-hybrid: GPU zone 101.0 C >= 95.0 C inside GPU ubatch 3 (graph stopped) after 16 of 38 GPU rows' "$OUT/hs-heatmid.err" \
  && grep -q '^metric: hyb_c0_heat_mid=1$' "$OUT/hs-heatmid.err" && grep -q '^metric: hyb_c0_n_first=16$' "$OUT/hs-heatmid.err" \
  || { echo "hs-heatmid: expected a stop inside GPU ubatch 3 with 16 GPU rows kept" >&2; fail=1; }
grep -q 'moe-hybrid: GPU zone 101.0 C >= 95.0 C inside GPU ubatch 1 (graph stopped) after 0 of 38' "$OUT/hs-heatmid0.err" \
  && grep -q '^metric: hyb_c0_n_first=0$' "$OUT/hs-heatmid0.err" || { echo "hs-heatmid0: expected a stop inside GPU ubatch 1" >&2; fail=1; }
# the sampler thread (every 1 ms): a 101 C spike at call 2 only (then 30 C). Whether the thread or the boundary
# reads it, the max of ubatch 1 is 101 C: every chunk stops, inside ubatch 1 (thread reading -> abort callback: 0
# GPU rows) or at its end (8 rows), also when the boundary reads 30 C. Which one is timing; the ids are the same.
hs hs-heatspike hs-ref8one "${U8[@]}" --hybrid-test-zone-seq 30,101,30 --hybrid-heat-sample-ms 1
[ "$(grep -c -E 'moe-hybrid: GPU zone 101.0 C >= 95.0 C (after 8 of|inside GPU ubatch 1 \(graph stopped\) after 0 of)' "$OUT/hs-heatspike.err")" = 3 ] || { echo "hs-heatspike: expected a stop in or after GPU ubatch 1 x3" >&2; fail=1; }
# NaN during a chunk (30 C at routing, then NaN): the GPU part stops at the next boundary (readings at boundaries
# only: after 8 rows) or inside the running ubatch (one reading per CPU node: ubatch 1, 0 rows); one line per chunk
hs hs-tnan30   hs-ref8one "${U8[@]}" --hybrid-test-zone-seq 30,nan
[ "$(grep -c 'moe-hybrid: GPU zone unreadable or not finite during the chunk after 8 of' "$OUT/hs-tnan30.err")" = 3 ] \
  && [ "$(grep -c '^metric: hyb_c[0-9]_heat_stop=1$' "$OUT/hs-tnan30.err")" = 3 ] || { echo "hs-tnan30: expected a stop after 8 GPU rows x3" >&2; fail=1; }
hs hs-tnanmid  hs-ref8one "${U8[@]}" --hybrid-test-zone-seq 30,nan --hybrid-heat-sample-ms -1
[ "$(grep -c 'moe-hybrid: GPU zone unreadable or not finite inside GPU ubatch 1 (graph stopped) after 0 of' "$OUT/hs-tnanmid.err")" = 3 ] \
  || { echo "hs-tnanmid: expected a stop inside GPU ubatch 1 x3" >&2; fail=1; }
# first GPU ubatch smaller (policy.ubatch_first, 512 by default; here 8 rows of a 16-row GPU ubatch): the boundary
# readings come after 8 and 24 rows, so the 96 C reading at call 3 stops after 24 rows (ids = one pass at -ub 8).
# hs-first5: a first ubatch of 5 rows leaves 38 - 5 = 33 = 2 x 16 + 1: the 1-row tail is avoided (16 + 15 + 2),
# all rows on the GPU, no fallback (a 1-row graph is refused by the engine). Ids differ by split: not compared.
hs hs-first    hs-ref8one "${U8[@]}" --hybrid-ub 16 --hybrid-first-ub 8 --hybrid-test-hot-call 3 --hybrid-test-hot-c 96
[ "$(grep -c 'moe-hybrid: GPU zone 96.0 C >= 95.0 C after 24 of' "$OUT/hs-first.err")" = 3 ] || { echo "hs-first: expected a stop after 8 + 16 GPU rows x3" >&2; fail=1; }
"$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-then "$T2" --hybrid-then "$ROOT/bench/prompts/prose.txt" "${U8[@]}" --hybrid-ub 16 --hybrid-first-ub 5 \
  > "$OUT/hs-first5.txt" 2> "$OUT/hs-first5.err" || { echo "hs-first5: exit $?" >&2; fail=1; }
hs_is hs-first5 "gpu gpu gpu" 0 3
grep -q '^metric: hyb_c0_n_first=38$' "$OUT/hs-first5.err" || { echo "hs-first5: expected 38 GPU rows in chunk 0" >&2; fail=1; }
echo "hs-first5      $(sed -n -E 's/^metric: hyb_(c[0-9]_n_first|n_fallbacks)=/\1=/p' "$OUT/hs-first5.err" | tr '\n' ' ')"
# cancel / memory guard (ingest() -7, rows kept). hs-cancel: set_cancel(true) at call 2000 (inside GPU ubatch 3, as
# hs-heatmid) in each chunk: 16 rows kept, --hybrid-test-resume ingests the rest (GPU again), so the split equals
# hs-ref8's. hs-memguard: the guard reads 100,000 kB from chunk 1: stop before GPU ubatch 1 (0 rows), conversation of
# chunk 0 kept (n_past 135), resume reads chunk 1 again. hs-cancelcpu: GPU off, cancel at the routing reading: 0 rows,
# resume. Without --hybrid-test-resume the tool exits 1 and reports n_past (rows kept).
hs hs-cancel    hs-ref8    "${U8[@]}" --hybrid-heat-sample-ms -1 --hybrid-test-cancel-call 2000 --hybrid-test-resume
hs hs-memguard  hs-ref8    "${U8[@]}" --hybrid-test-guard-mem 100000 --hybrid-test-guard-chunk 1 --hybrid-test-resume
hs hs-cancelcpu hs-ref8one --hybrid-gpu off -ub 8 -b 8 --hybrid-test-zone 30 --hybrid-test-cancel-call 1 --hybrid-test-resume
[ "$(grep -c 'moe-hybrid: GPU part stopped (cancel) inside GPU ubatch 3 (graph stopped) after 16 of' "$OUT/hs-cancel.err")" = 3 ] \
  && [ "$(grep -c '^metric: hyb_c[0-9]_stopped_kept=16$' "$OUT/hs-cancel.err")" = 3 ] || { echo "hs-cancel: expected a cancel inside GPU ubatch 3 with 16 rows kept x3" >&2; fail=1; }
grep -q 'moe-hybrid: GPU part stopped (memory, MemAvailable 100000 kB) before GPU ubatch 1 after 0 of 53' "$OUT/hs-memguard.err" \
  && grep -q '^moe-session: chunk 1 stopped (memory) after 0 of 54 tokens; n_past 135$' "$OUT/hs-memguard.err" \
  && ! grep -q '^metric: hyb_c[02]_stopped' "$OUT/hs-memguard.err" || { echo "hs-memguard: expected a memory stop in chunk 1 only, conversation kept" >&2; fail=1; }
[ "$(grep -c '^metric: hyb_c[0-9]_stopped=cancel$' "$OUT/hs-cancelcpu.err")" = 3 ] || { echo "hs-cancelcpu: expected a cancel in each chunk" >&2; fail=1; }
refused hs-cancel0  'stopped (code -7, cancel); n_past 16$' "$HS" "${COMMON[@]}" --moe-flash-mib 64 "${U8[@]}" --hybrid-heat-sample-ms -1 --hybrid-test-cancel-call 2000
refused hs-memguard0 'stopped (code -7, memory); n_past 135$' "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-then "$T2" "${U8[@]}" --hybrid-test-guard-mem 100000 --hybrid-test-guard-chunk 1
# default stop rule: 2 readings >= the limit within 1 s (boundary readings here, a few ms to ~40 ms apart, so
# --hybrid-heat-gap-ms 0: the 50 ms gap between counted readings is tested in test-hybrid-policy). hs-heatk2: 96 C from
# call 3 -> calls 3 and 4 -> stop after 24 rows x3. hs-heatk2spk: one 96 C reading (30,96,30): no stop, same split.
# hs-heatk2two: 96 C at calls 2 and 4: stop after 24 rows (call 4 = after ubatch 3). hs-heatk3: --hybrid-heat-k 3 is
# above the default: capped at 2 (log line). A window below 1 s or a gap above 50 ms is refused (a weaker stop).
K2=(--hybrid-stage host --hybrid-min-tokens 2 --hybrid-ub 8 -ub 8 --hybrid-test-zone 30 --hybrid-heat-sample-ms 0 --hybrid-heat-gap-ms 0)
hs hs-heatk2    hs-ref8one "${K2[@]}" --hybrid-test-hot-call 3 --hybrid-test-hot-c 96
hs hs-heatk2spk hs-ref8    "${K2[@]}" --hybrid-test-zone-seq 30,96,30 --hybrid-same-split
hs hs-heatk2two hs-ref8one "${K2[@]}" --hybrid-test-zone-seq 30,96,30,96
hs hs-heatk3    hs-ref8one "${K2[@]}" --hybrid-test-hot-call 3 --hybrid-test-hot-c 96 --hybrid-heat-k 3
for n in hs-heatk2 hs-heatk2two hs-heatk3; do
  [ "$(grep -c 'moe-hybrid: GPU zone 96.0 C >= 95.0 C after 24 of' "$OUT/$n.err")" = 3 ] || { echo "$n: expected a stop after 24 GPU rows x3" >&2; fail=1; }
done
refused hs-heatwin1 'it may only make the stop stricter' "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-heat-window-ms 1
refused hs-heatgap  'it may only make the stop stricter' "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-heat-gap-ms 51
for n in hs-heatk2spk; do
  if grep -q '^metric: hyb_c[0-9]_heat_stop=1$' "$OUT/$n.err"; then echo "$n: heat stop without 2 readings >= the limit within the window" >&2; fail=1; fi
done
grep -q 'moe-hybrid: heat stop after 3 readings is above the default: 2 used' "$OUT/hs-heatk3.err" || { echo "hs-heatk3: k not capped" >&2; fail=1; }
# teacher forcing (--hybrid-force-ids): the ids of hs-ref forced on hs-ref's run: same text, ids and logits;
# hs-forcex: id 0 replaced by another id: every moe_force line after it keeps the forced ids
sed -n 's/^moe_tok: i=[0-9]* id=//p' "$OUT/hs-ref.tok" > "$OUT/hs-ref.ids"
hs hs-force     hs-ref --hybrid-gpu off --hybrid-same-split --hybrid-force-ids "$OUT/hs-ref.ids"
[ "$(grep -c '^moe_force:' "$OUT/hs-force.err")" = "$(wc -l < "$OUT/hs-ref.ids" | tr -d ' ')" ] || { echo "hs-force: expected one moe_force line per id" >&2; fail=1; }
X="$(awk 'NR == 1 { a = $1 } $1 != a { print; exit }' "$OUT/hs-ref.ids")" # the first id that differs from id 0
{ echo "$X"; tail -n +2 "$OUT/hs-ref.ids"; } > "$OUT/hs-forcex.ids"
MOE_LOG_TOPK=400 "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-then "$T2" --hybrid-then "$ROOT/bench/prompts/prose.txt" --hybrid-gpu off --hybrid-same-split \
  --hybrid-force-ids "$OUT/hs-forcex.ids" > "$OUT/hs-forcex.txt" 2> "$OUT/hs-forcex.err" || { echo "hs-forcex: exit $?" >&2; fail=1; }
[ "$(sed -n 's/^moe_force: i=[0-9]* sampled=[0-9]* forced=//p' "$OUT/hs-forcex.err" | tr '\n' ' ')" = "$(tr '\n' ' ' < "$OUT/hs-forcex.ids")" ] \
  && grep -q "^moe_force: i=0 sampled=$(sed -n 1p "$OUT/hs-ref.ids") forced=$X\$" "$OUT/hs-forcex.err" || { echo "hs-forcex: forced ids not used" >&2; fail=1; }
# ids the model cannot have: refused before any chunk (a bad id would reach the decode graph)
printf '1 2 999999999\n' > "$OUT/hs-forcebad.ids"; printf '1 -1\n' > "$OUT/hs-forceneg.ids"; printf '1 x 3\n' > "$OUT/hs-forcenan.ids"
refused hs-forcebad 'id 999999999 (item 2) is outside the vocabulary' "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-force-ids "$OUT/hs-forcebad.ids"
refused hs-forceneg 'id -1 (item 1) is outside the vocabulary' "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-force-ids "$OUT/hs-forceneg.ids"
refused hs-forcenan 'item 1 of .* is not an integer id' "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-force-ids "$OUT/hs-forcenan.ids"
refused hs-heat96 'may only lower' "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-heat-stop 96
# the conversation cannot be put back on the decode context (injected at chunk 1): ingest() -4, ctx() an empty
# context (n_past 0), the tool stops with an error and no crash
refused hs-lost 'conversation lost (code -4); decode context present, n_past 0' "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-then "$T2" "${G[@]}" --hybrid-min-tokens 2 --hybrid-fail 5 --hybrid-fail-chunk 1
grep -q 'moe-hybrid: the conversation could not be restored' "$OUT/hs-lost.err" || { echo "hs-lost: no log line" >&2; fail=1; }
# not available at start: no expert file / a file this build has no device for -> CPU, one line; "on" refuses to start
hs hs-nofile   hs-ref --hybrid-same-split --hybrid-min-tokens 2 --hybrid-stage "$OUT/no-such-file.gpux"
hs_is hs-nofile "cpu cpu cpu" 0 0
[ "$(grep -c 'moe-hybrid: GPU prompt path not available' "$OUT/hs-nofile.err")" = 1 ] || { echo "hs-nofile: expected one log line" >&2; fail=1; }
refused hs-on-nodev 'GPU prompt path not available' "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-gpu on --hybrid-stage "$OUT/no-such-file.gpux"
# the off switch: one chunk, CPU route in one pass = llama-completion with the same pool (ids and top-5 logits)
MOE_LOG_TOPK=96 "$BUILD/bin/llama-completion" "${COMMON[@]}" --moe-flash-mib 64 > "$OUT/hs-lc.txt" 2> "$OUT/hs-lc.err"
MOE_LOG_TOPK=96 "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-gpu off > "$OUT/hs-off1.txt" 2> "$OUT/hs-off1.err"
MOE_LOG_TOPK=96 "$HS" "${COMMON[@]}" --moe-flash-mib 64 --hybrid-stage host > "$OUT/hs-auto1.txt" 2> "$OUT/hs-auto1.err"
grep -E '^moe_to(k|pk):' "$OUT/hs-lc.err" > "$OUT/hs-lc.tok"
for n in hs-off1 hs-auto1; do
  grep -E '^moe_to(k|pk):' "$OUT/$n.err" > "$OUT/$n.tok"
  if [ -s "$OUT/hs-lc.tok" ] && cmp -s "$OUT/hs-lc.tok" "$OUT/$n.tok"; then r=identical; else r=DIFFERS; fail=1; fi
  printf '%-14s %-9s to llama-completion (ids, top-5 logits)\n' "$n" "$r"
done
if ! cmp -s "$OUT/stock.txt" "$OUT/hs-lc.txt"; then echo "hs-lc: llama-completion with MOE_LOG_TOPK differs from stock" >&2; fail=1; fi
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
# staging ring with the core on the GPU: off while Metal may offload the expert matmul (op offload), on without it
MOE_FLASH_STAGE_RING=1 gcheck gpu-ring1 stock-gpu-off -ngl 99 --moe-flash-mib 64 --no-op-offload
ring_on gpu-pool 0; ring_on gpu-pool-off 16; ring_on gpu-ring1 1
[ "$fail" = 0 ] && echo "GPU E2E PASS" || { echo "GPU E2E FAIL" >&2; exit 1; }
