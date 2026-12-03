#!/usr/bin/env bash
# Expert-precision experiment, one variant per argument: TYPE or TYPE-im (with results/precision/gate_up.imatrix.gguf).
#   tools/quality/precision_all.sh q2_k-im q3_k-im q2_k iq3_xxs-im
# Requantizes only blk.*.ffn_gate_up_exps.weight of the QAT Q4_0 GGUF (ffn_down_exps has 704 columns, which no
# 256-block type accepts, so it stays Q4_0), checks that every other tensor is byte-identical, runs
# With an imatrix llama-quantize would also turn the first layers' ffn_down / ffn_down_exps into Q4_1; the
# ffn_down=q4_0 pin keeps them as they are. Then runs
# precision_run.py (ppl, self, engine), then deletes the GGUF unless KEEP=1 (disk: one variant at a time).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
SRC=models/gemma-4-26b-qat-q4_0/gemma-4-26B_q4_0-it.gguf
OUT=results/precision; mkdir -p models/gemma-4-26b-precision
for v in "$@"; do
  t="${v%-im}"; im=(); [ "$v" != "$t" ] && im=(--imatrix "$OUT/gate_up.imatrix.gguf")
  f="models/gemma-4-26b-precision/gemma-4-26B-core-q4_0-gate_up_exps-$v.gguf"
  s=$(date +%s)
  [ -f "$f" ] || build/precision/bin/llama-quantize --allow-requantize ${im[@]+"${im[@]}"} --tensor-type "ffn_gate_up_exps=$t" --tensor-type "ffn_down=q4_0" "$SRC" "$f" Q4_0 6 > "$OUT/quantize-$v.log" 2>&1 \
    || { echo "$v: quantize failed, see $OUT/quantize-$v.log"; rm -f "$f"; continue; }
  echo "$v: quantized in $(( $(date +%s) - s ))s"
  (cd tools/quality && python3 precision_same_core.py "$ROOT/$SRC" "$ROOT/$f") > "$OUT/same-core-$v.txt" 2>&1; cat "$OUT/same-core-$v.txt"
  python3 tools/quality/precision_run.py "$v" "$f"
  [ "${KEEP:-0}" = 1 ] || rm -f "$f"
done
