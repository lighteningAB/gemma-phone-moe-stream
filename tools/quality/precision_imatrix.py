#!/usr/bin/env python3
"""Importance matrix for requantizing the routed experts (expert-precision experiment).

  python3 tools/quality/precision_imatrix.py [--chunks 64]

Text: results/quality/wiki.test.raw from character 600,000 on (the quality slices use the start of the file: 16
chunks of 512 tokens for ppl, 40 for ppl_big, far below that offset), written to results/precision/imatrix-text.txt.
Runs llama-imatrix (stock path, model fully in RAM, -c 512) through precision_run.run(), i.e. only when no other
llama job is running. The binary is a copy named llama-cli-imatrix so that tools/quality/tasks.py's own guard
(which matches llama-cli) sees it. Output: results/precision/gate_up.imatrix.gguf (+ imatrix.log).
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import precision_run as P

ap = argparse.ArgumentParser()
ap.add_argument("--chunks", default="64")
a = ap.parse_args()
out = os.path.join(P.ROOT, "results/precision")
text = open(P.WIKI, encoding="utf-8").read()[600_000:1_000_000]
open(f"{out}/imatrix-text.txt", "w", encoding="utf-8").write(text)
model = os.path.join(P.ROOT, "models/gemma-4-26b-qat-q4_0/gemma-4-26B_q4_0-it.gguf")
rc, o, e = P.run([os.path.join(P.ROOT, "build/precision/bin/llama-cli-imatrix"), "-m", model, "-f", f"{out}/imatrix-text.txt",
                  "-o", f"{out}/gate_up.imatrix.gguf", "-c", "512", "--chunks", a.chunks, "-t", "6", "--seed", "1",
                  "--no-ppl", "--no-repack"], f"{out}/imatrix.log")
print("imatrix rc", rc, e[-600:])
