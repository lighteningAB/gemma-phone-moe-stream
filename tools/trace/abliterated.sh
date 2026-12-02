#!/bin/sh
# Collect the same prompts on the abliterated Q4_K model and compare routing with the original.
# Needs models/gemma-4-26b-abliterated/<Q4_K gguf> (hf download huihui-ai/Huihui-gemma-4-26B-A4B-it-qat-q4_0-unquantized-abliterated-GGUF <file> --local-dir models/gemma-4-26b-abliterated)
set -e
cd "$(dirname "$0")/../.."
M=models/gemma-4-26b-abliterated/Huihui-gemma-4-26B-A4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf
[ -f "$M" ] || { echo "missing $M"; exit 1; }
python3 tools/trace/collect.py --tag abl-q4_k --model "$M"
.venv/bin/python tools/trace/compare.py --a q4_0-qat --b abl-q4_k --control q4_0-qat-ub64
