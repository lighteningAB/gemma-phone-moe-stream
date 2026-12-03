#!/usr/bin/env python3
"""Summarise results/quality: perplexity, cache simulation (LRU 1/2/4 GB), decode speed, plots.
usage (repo .venv): analyze.py   -> prints a markdown table, writes results/quality/summary.json and docs/img/experts-per-token-*.png"""
import glob, gzip, json, os, re, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools/trace"))
import cachesim, tracelib  # noqa: E402

R = f"{ROOT}/results/quality"
EXPERT_MB = 3.345408
SLOTS = {1: 9, 2: 19, 4: 39}  # decimal GB -> slots per layer (floor(GB / (30 x 3,345,408)))
KS = [8, 6, 4, 2]
S = {}
for k in KS:
    s = {}
    for tag, fn in (("", f"{R}/ppl/k{k}.log"), ("self_", f"{R}/ppl/self-k{k}.log")):
        t = open(fn).read()
        # PPL in KL mode is computed from the same per-token logits for base and test, so the k=8 value is taken
        # from the k=6 log's "Mean PPL(base)" (it differs slightly from the "Final estimate" of the saving run).
        src = open(fn.replace(f"k{k}.log", "k6.log")).read() if k == 8 else t
        m = re.search(r"Mean PPL\(" + ("base" if k == 8 else "Q") + r"\)\s*:\s*([\d.]+)\s+\S+\s+([\d.]+)", src)
        assert m, (k, fn)
        s[tag + "ppl"], s[tag + "ppl_err"] = float(m[1]), float(m[2])
        if k == 8:
            s[tag + "kld"] = s[tag + "top1"] = 0.0
        else:
            s[tag + "kld"] = float(re.search(r"Mean\s+KLD:\s*([\d.]+)", t)[1])
            s[tag + "top1"] = float(re.search(r"Same top p:\s*([\d.]+)", t)[1])
    miss = {g: [] for g in SLOTS}
    ntok = 0
    for f in sorted(glob.glob(f"{R}/gen/k{k}/*.trace.gz")):
        tr = tracelib.load(f)
        L, T, kk = tr.gen_ids.shape
        assert kk == k, (f, kk)
        ntok += T
        for g, n in SLOTS.items():
            ms = sum(cachesim.lru(tr.gen_ids[l], n).sum() for l in range(L))  # misses over all layers
            miss[g].append((ms, T, L * T * k))
    s["gen_tokens"] = ntok
    for g in SLOTS:
        # mean of per-trace values (equal weight per trace, like the routing note)
        s[f"hit{g}"] = float(np.mean([1 - a / c for a, _, c in miss[g]]))
        s[f"mb{g}"] = float(np.mean([a / t_ * EXPERT_MB for a, t_, _ in miss[g]]))
    sp = [r["tps"] for r in json.load(open(f"{R}/speed2/summary.json")) if r["k"] == k and r["tps"]]
    s["tps"] = sp
    S[k] = s
json.dump(S, open(f"{R}/summary.json", "w"), indent=1)
print("| k | wiki PPL | KLD | same top-1 | self PPL | KLD | same top-1 | hit 1/2/4 GB | MB/token 1/2/4 GB | tok/s |\n|---|---|---|---|---|---|---|---|---|---|")
for k in KS:
    s = S[k]
    print(f"| {k} | {s['ppl']:.0f} | {s['kld']:.3f} | {s['top1'] or 100:.1f}% | {s['self_ppl']:.2f} | {s['self_kld']:.3f} | {s['self_top1'] or 100:.1f}% | "
          + " / ".join(f"{100*s[f'hit{g}']:.1f}%" for g in SLOTS)
          + " | " + " / ".join(f"{s[f'mb{g}']:.0f}" for g in SLOTS) + " | " + ", ".join(f"{x:.1f}" for x in s["tps"]) + " |")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
img = f"{ROOT}/docs/img"
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].plot(KS, [S[k]["kld"] for k in KS], marker="o", label="wikitext-2 (8,192 tokens)")
ax[0].plot(KS, [S[k]["self_kld"] for k in KS], marker="s", label="chat text, k=8 answers")
ax[0].set_xlabel("routed experts per token (k)"); ax[0].set_ylabel("mean KL divergence from k=8 (nats)"); ax[0].legend(fontsize=8)
ax[0].set_xticks(KS); ax[0].invert_xaxis(); ax[0].grid(alpha=.3)
ax[1].plot(KS, [np.mean(S[k]["tps"]) if S[k]["tps"] else np.nan for k in KS], marker="o", color="C1")
ax[1].set_xlabel("routed experts per token (k)"); ax[1].set_ylabel("Mac decode tok/s (4 GB pool)"); ax[1].set_xticks(KS)
ax[1].invert_xaxis(); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{img}/experts-per-token-quality-speed.png", dpi=130)
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for g in SLOTS:
    ax.plot(KS, [S[k][f"mb{g}"] for k in KS], marker="o", label=f"{g} GB pool (LRU)")
ax.set_xlabel("routed experts per token (k)"); ax.set_ylabel("MB read from flash per token"); ax.set_xticks(KS)
ax.invert_xaxis(); ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig(f"{img}/experts-per-token-io.png", dpi=130)
