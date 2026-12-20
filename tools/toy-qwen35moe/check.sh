#!/usr/bin/env bash
# Greedy output of the engine must be byte-identical to stock llama.cpp --no-repack on a toy qwen35moe model.
# Usage: tools/toy-qwen35moe/check.sh TOY.gguf [OUTDIR]    Env: BUILD (default build/host-cpu), POOL (MiB, default 200)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL="${1:?usage: $0 TOY.gguf [OUTDIR]}"; BUILD="${BUILD:-$ROOT/build/host-cpu}"; OUT="${2:-$BUILD/e2e-qwen}"; POOL="${POOL:-200}"
mkdir -p "$OUT"
C=("$BUILD/bin/llama-completion" -m "$MODEL" -f "$ROOT/bench/prompts/prose.txt" -n 64 -c 2048 -t 4 --temp 0 --seed 1 -no-cnv --no-display-prompt --no-repack --ignore-eos)
"${C[@]}" > "$OUT/stock.txt" 2> "$OUT/stock.err"
"${C[@]}" -ub 1 > "$OUT/stock-ub1.txt" 2> "$OUT/stock-ub1.err"
[ -s "$OUT/stock.txt" ] || { echo "stock run wrote nothing, see $OUT/stock.err" >&2; exit 1; }
fail=0
run() { # name, reference, options
  local n="$1" ref="$2" r=identical; shift 2
  "${C[@]}" "$@" > "$OUT/$n.txt" 2> "$OUT/$n.err" || { echo "$n: exit $?, see $OUT/$n.err"; fail=1; return; }
  cmp -s "$OUT/$ref.txt" "$OUT/$n.txt" || { r=DIFFERS; fail=1; }
  printf '%-12s %-9s %s | %s\n' "$n" "$r" "$*" "$(sed -nE 's/^metric: ((hit_rate_decode|staged_ubatches|hf_joins)=.*)/\1/p' "$OUT/$n.err" | tr '\n' ' ')"
}
P=(--moe-flash-mib "$POOL")
run nopool       stock     --moe-flash
run pool-io1     stock     "${P[@]}" --moe-flash-io-threads 1
run pool-io4     stock     "${P[@]}" --moe-flash-io-threads 4
run direct-lfu   stock     "${P[@]}" --moe-flash-io-threads 4 --moe-flash-direct --moe-flash-policy lfu
run ub1          stock-ub1 "${P[@]}" --moe-flash-io-threads 4 --moe-flash-direct -ub 1
export MOE_FLASH_HITS_FIRST=1
run hits-first   stock     "${P[@]}" --moe-flash-io-threads 4 --moe-flash-direct --moe-flash-policy lfu
# The output is the same when the experts are loaded whole, so check that too: every expert tensor must stay on storage.
"${C[@]}" "${P[@]}" -n 1 -lv 5 > /dev/null 2> "$OUT/lazy.err" || { echo "lazy: exit $?, see $OUT/lazy.err"; fail=1; }
lazy=$(grep -ac '_exps.weight .*lazy read enabled' "$OUT/lazy.err" || true)
[ "$lazy" -ge "${EXPERT_TENSORS:-24}" ] && r=ok || { r=FAILS; fail=1; }
printf '%-12s %-9s %s\n' on-storage "$r" "$lazy of ${EXPERT_TENSORS:-24} expert tensors read on demand"
exit $fail
