#!/usr/bin/env python3
"""Token and logit match of two runs that logged MOE_LOG_TOPK lines (llama-completion or llama-moe-hybrid).
usage: python3 bench/hyb-match.py A B     A, B = a stderr file or a bench/run.py result dir; A = reference"""
import glob, os, re, sys
def load(p):
    if os.path.isdir(p):
        p = glob.glob(f"{p}/raw/*/rep1/stderr.txt")[0]
    e = open(p, errors="replace").read()
    ids = [int(x) for x in re.findall(r"^moe_tok: i=\d+ id=(\d+)", e, re.M)]
    top = {}
    for t, r, i, l in re.findall(r"^moe_topk: tok=(\d+) rank=(\d+) id=(\d+) logit=(\S+)", e, re.M):
        top.setdefault(int(t), []).append((int(i), float(l)))
    return ids, top
a, ta = load(sys.argv[1]); b, tb = load(sys.argv[2])
n = min(len(a), len(b)); pre = next((i for i in range(n) if a[i] != b[i]), n)
print(f"generated A {len(a)}, B {len(b)}; equal prefix {pre} of {n}; equal by position {sum(a[i] == b[i] for i in range(n))} of {n}")
k = [i for i in range(min(pre + 1, n)) if i in ta and i in tb]   # positions with the same context in both runs
if k:
    d = [abs(ta[i][0][1] - tb[i][0][1]) for i in k if ta[i][0][0] == tb[i][0][0]]
    same5 = sum(ta[i] == tb[i] for i in k)
    mar = lambda t, i: t[i][0][1] - t[i][1][1]
    print(f"same-context positions {len(k)}: top-5 lines identical in {same5}; |top-1 logit A - B| token 0 {abs(ta[0][0][1] - tb[0][0][1]):.6f}, "
          f"mean {sum(d) / max(len(d), 1):.6f}, max {max(d or [0]):.6f}; top-1 equal in {sum(ta[i][0][0] == tb[i][0][0] for i in k)}")
    print(f"A margin (top-1 minus top-2): min {min(mar(ta, i) for i in k):.3f}; positions under 1.0: {sum(mar(ta, i) < 1.0 for i in k)}")
    if pre < n and pre in ta and pre in tb:
        print(f"first difference at token {pre}: A margin {mar(ta, pre):.4f} {ta[pre][:3]}, B margin {mar(tb, pre):.4f} {tb[pre][:3]}")
