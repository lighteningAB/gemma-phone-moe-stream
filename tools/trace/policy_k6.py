"""Eviction policies at k = 6 and the engine's 4 GB pool (42 slots per layer), from the k = 8 traces.

usage: .venv/bin/python tools/trace/policy_k6.py [TRACE_DIR] [--slots 42] [--k 6]

k = 6 routing = each token's 6 highest-weight experts of the traced 8 (the top 6 of the same router logits).
Prints misses per generated token over all layers, cold (empty cache at the first generated token, as the
engine's hit_rate_decode) and warm (tokens >= 100), per policy:
  LRU; LFU-aging with halving every 16 / 32 / 64 (engine) / 128 / 256 tokens; weight-LFU (counts add the
  router weight instead of 1, aging 64); Belady (offline optimum: a bound, not a policy).
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cachesim, tracelib  # noqa: E402


def wlfu(seq, w, n, aging_every=64):
    """LFU-aging where a use adds the expert's router weight (score-aware)."""
    cache, cnt = {}, {}
    out = np.zeros(len(seq), np.int32)
    for t, (row, wr) in enumerate(zip(seq.tolist(), w.tolist())):
        if aging_every and t and t % aging_every == 0:
            for e in cnt:
                cnt[e] *= 0.5
        m = 0
        for e, x in zip(row, wr):
            cnt[e] = cnt.get(e, 0.0) + x
            if e not in cache:
                m += 1
            cache[e] = t
        if len(cache) > n:
            for e in sorted(cache, key=lambda e: (cnt[e], cache[e]))[: len(cache) - n]:
                del cache[e]
        out[t] = m
    return out


ap = argparse.ArgumentParser()
ap.add_argument("dir", nargs="?", default="results/traces/q4_0-qat")
ap.add_argument("--slots", type=int, default=42)
ap.add_argument("--k", type=int, default=6)
a = ap.parse_args()

policies = {
    "LRU": lambda s, w, n: cachesim.lru(s, n),
    "LFU-aging 16": lambda s, w, n: cachesim.lfu(s, n, 16),
    "LFU-aging 32": lambda s, w, n: cachesim.lfu(s, n, 32),
    "LFU-aging 64 (engine)": lambda s, w, n: cachesim.lfu(s, n, 64),
    "LFU-aging 128": lambda s, w, n: cachesim.lfu(s, n, 128),
    "LFU-aging 256": lambda s, w, n: cachesim.lfu(s, n, 256),
    "weight-LFU 64": lambda s, w, n: wlfu(s, w, n, 64),
    "Belady (bound)": lambda s, w, n: cachesim.belady(s, n),
}
tot = {p: [0, 0, 0, 0] for p in policies}  # cold misses, cold tokens, warm misses, warm tokens
for path in sorted(glob.glob(os.path.join(a.dir, "*.trace.gz"))):
    tr = tracelib.load(path)
    L, T, _ = tr.gen_ids.shape
    for l in range(L):
        order = np.argsort(-tr.gen_w[l], axis=1)[:, : a.k]
        s = np.take_along_axis(tr.gen_ids[l].astype(np.int32), order, axis=1)
        w = np.take_along_axis(tr.gen_w[l], order, axis=1)
        for p, f in policies.items():
            m = f(s, w, a.slots)
            tot[p][0] += int(m.sum())
            tot[p][2] += int(m[100:].sum())
            if l == 0:
                tot[p][1] += T
                tot[p][3] += max(0, T - 100)
    print(f"{os.path.basename(path)}: {T} tokens", file=sys.stderr)
print(f"k = {a.k}, {a.slots} slots per layer, {a.dir}")
print("| policy | misses / token, cold | misses / token, warm (tokens >= 100) |")
print("|---|---|---|")
for p, (cm, ct, wm, wt) in tot.items():
    print(f"| {p} | {cm / ct:.2f} | {wm / wt:.2f} |")
