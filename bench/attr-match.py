#!/usr/bin/env python3
"""Token match of two runs with MOE_LOG_TOPK: python3 bench/attr-match.py <dir A> <dir B>   (A = reference)"""
import glob, re, sys
def load(d):
    err = open(glob.glob(f"{d}/raw/*/rep1/stderr.txt")[0], errors="replace").read()
    ids = [int(x) for x in re.findall(r"^moe_tok: i=\d+ id=(\d+)", err, re.M)]
    top = {}
    for t, r, i, l, p in re.findall(r"^moe_topk: tok=(\d+) rank=(\d+) id=(\d+) logit=(\S+) piece='(.*)'$", err, re.M):
        top.setdefault(int(t), []).append((int(i), float(l), p))
    m = re.search(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", err)
    return ids, top, int(m[2]), int(m[2]) / float(m[1]) * 1000
a, ta, na, sa = load(sys.argv[1]); b, tb, nb, sb = load(sys.argv[2])
n = min(len(a), len(b)); pre = next((i for i in range(n) if a[i] != b[i]), n)
print(f"prompt {na} tokens; A {sa:.1f} tok/s, B {sb:.1f} tok/s; generated A {len(a)}, B {len(b)}")
print(f"equal prefix {pre} of {n}; equal by position {sum(a[i] == b[i] for i in range(n))} of {n}")
# top-1 agreement where both runs saw the same context: positions 0..pre (the first differing position included)
cmp = min(pre + 1, n)
print(f"top-1 agreement on the same context: {min(pre, n)} of {cmp}")
mar = lambda t, i: t[i][0][1] - t[i][1][1]
ma = sorted(mar(ta, i) for i in range(min(pre, n))) if pre else []
if ma: print(f"A margins over the equal prefix: min {ma[0]:.3f}, median {ma[len(ma)//2]:.3f}; positions with margin < 1.0: {sum(x < 1.0 for x in ma)}")
# largest change of a top-1 logit and of the top-2 gap over the equal prefix
if pre:
    dl = [abs(ta[i][0][1] - tb[i][0][1]) for i in range(min(pre, n))]
    dm = [abs(mar(ta, i) - mar(tb, i)) for i in range(min(pre, n)) if ta[i][1][0] == tb[i][1][0]]
    print(f"|top-1 logit A - B| over the prefix: mean {sum(dl)/len(dl):.3f}, max {max(dl):.3f}; |margin A - B| (same runner-up, {len(dm)} positions): mean {sum(dm)/max(len(dm),1):.3f}, max {max(dm or [0]):.3f}")
if pre < n:
    for nm, t in (("A", ta), ("B", tb)):
        print(f"  first difference at {pre}, {nm}: margin {mar(t, pre):.4f}  " + "  ".join(f"{i} {p!r} {l:.3f}" for i, l, p in t[pre][:3]))
