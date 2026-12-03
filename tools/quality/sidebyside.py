#!/usr/bin/env python3
"""Write results/quality/generations.md: for the 6 sanity prompts, the greedy 300-token output at k = 8, 6, 4, 2."""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, f"{ROOT}/tools/trace")
import collect
SANITY = ["prose-sky", "prose-press", "code-intervals", "code-lru", "json-people", "json-products"]
o = ["# Greedy generations at k = 8, 6, 4, 2 routed experts per token\n",
     "300 tokens, temperature 0, seed 1, Gemma turn format without thinking; text exactly as printed (raw).\n"]
for n in SANITY:
    o.append(f"\n## {n}\n\nPrompt: {collect.PROMPTS[n][2][-1][1][:400]!r}\n")
    for k in (8, 6, 4, 2):
        t = open(f"{ROOT}/results/quality/gen/k{k}/{n}.txt").read()
        o.append(f"\n### k = {k}\n\n~~~text\n{t.strip()}\n~~~\n")
open(f"{ROOT}/results/quality/generations.md", "w").write("".join(o))
