#!/usr/bin/env python3
"""Build results/quality/selftext.txt: the 9 chat prompts (Gemma turn format) each followed by the k=8 model's own
greedy answer (results/quality/gen/k8/*.txt). Used as a second, in-distribution text for perplexity / KL."""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, f"{ROOT}/tools/trace")
import collect
sys.path.insert(0, os.path.dirname(__file__))
GEN = ["prose-sky", "prose-press", "prose-advice", "code-intervals", "code-lru", "code-rust",
       "json-people", "json-products", "json-schema"]
out = []
for n in GEN:
    prompt = collect.render(collect.PROMPTS[n][2])
    ans = open(f"{ROOT}/results/quality/gen/k8/{n}.txt").read()
    out.append(prompt + ans.strip() + "<turn|>\n")
open(f"{ROOT}/results/quality/selftext.txt", "w").write("".join(out))
print(len("".join(out)), "chars")
