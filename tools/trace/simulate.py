"""Replay one trace through the cache simulators, to compare with the engine's measured hit rate.

usage: simulate.py TRACE [--slots 9,19,39,79]

Prints, per slot count and policy, the hit rate over all generated tokens (cold: empty cache at the
first generated token, which is what the engine's hit_rate_decode measures) and over tokens >= 100 (warm).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cachesim, tracelib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("--slots", default="9,19,39,79")
a = ap.parse_args()

tr = tracelib.load(a.trace)
L, T, k = tr.gen_ids.shape
print(f"{a.trace}: {T} generated tokens, {L} layers")
for n in map(int, a.slots.split(",")):
    for name, fn in (("lru", lambda s: cachesim.lru(s, n)), ("lfu", lambda s: cachesim.lfu(s, n, aging_every=64))):
        m = np.stack([fn(tr.gen_ids[l]) for l in range(L)])  # [L, T] misses
        cold = 1 - m.sum() / (L * T * k)
        warm = 1 - m[:, 100:].sum() / (L * max(T - 100, 1) * k)
        print(f"slots {n:3d} {name}: cold {cold:.4f}  warm {warm:.4f}")
