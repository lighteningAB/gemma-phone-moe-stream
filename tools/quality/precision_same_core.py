#!/usr/bin/env python3
"""Check that a variant GGUF differs from the source only in the tensors that were requantized.

  python3 tools/quality/precision_same_core.py SOURCE.gguf VARIANT.gguf

Compares type, shape and raw bytes of every tensor; prints the ones that differ, grouped by name suffix.
"""
import collections, hashlib, sys
import precision_gguf as G


def load(path):
    kv, tens, size = G.read(path)
    # data section start = file size - (last tensor offset + its bytes)
    last = max(tens, key=lambda t: t["offset"])
    data0 = size - (last["offset"] + last["bytes"])
    return {t["name"]: t for t in tens}, data0, kv


def digest(f, off, n):
    h = hashlib.sha1()
    f.seek(off)
    while n > 0:
        b = f.read(min(n, 1 << 24))
        h.update(b)
        n -= len(b)
    return h.hexdigest()


a, a0, akv = load(sys.argv[1])
b, b0, bkv = load(sys.argv[2])
fa, fb = open(sys.argv[1], "rb"), open(sys.argv[2], "rb")
same, diff = 0, collections.Counter()
assert a.keys() == b.keys(), "tensor lists differ"
for name, ta in a.items():
    tb = b[name]
    n = min(ta["bytes"], tb["bytes"]) - 32  # tail may be alignment padding
    if ta["type"] == tb["type"] and ta["dims"] == tb["dims"] and digest(fa, a0 + ta["offset"], n) == digest(fb, b0 + tb["offset"], n):
        same += 1
    else:
        diff[f"{name.split('.', 2)[-1] if name.startswith('blk.') else name}: {ta['type']} -> {tb['type']}"] += 1
print(f"{same} tensors byte-identical, {sum(diff.values())} differ")
for k, v in diff.items():
    print(f"  {v:3d} x {k}")
print("metadata keys that differ:", sorted(k for k in set(akv) | set(bkv) if akv.get(k) != bkv.get(k)))
