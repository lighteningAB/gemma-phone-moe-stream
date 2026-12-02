#!/usr/bin/env python3
"""Compare routing of two trace sets recorded on the same prompts (different models/quantisations).

  .venv/bin/python tools/trace/compare.py --a q4_0-qat --b abl-q4_k [--control q4_0-qat-ub64]

Prompt phase: the prompt tokens are identical, so expert sets are compared row by row (by position)
per layer: mean |A&B|/8 and Jaccard. Generated phase: tokens differ, so only distributions are
compared (Jensen-Shannon distance of pooled per-layer popularity, skew, reuse, LRU hit rate).
--control: a second trace set of model A on the same prompts with a different batch size; it gives the
noise floor of the row-by-row overlap caused by numerics alone.
"""
import argparse, glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cachesim, tracelib  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load(tag):
    d = os.path.join(ROOT, "results/traces", tag)
    return {os.path.basename(f)[:-9]: tracelib.load(f) for f in sorted(glob.glob(d + "/*.trace.gz"))}


def prompt_overlap(ta, tb):
    """per layer: (mean overlap fraction, mean jaccard, n rows) over rows present in both"""
    out = []
    for l in range(ta.n_layer):
        pa, ia, _ = ta.prompt[l]; pb, ib, _ = tb.prompt[l]
        common, xa, xb = np.intersect1d(pa, pb, return_indices=True)
        if len(common) < 2:
            out.append((np.nan, np.nan, len(common))); continue
        A = ia[xa].astype(int); B = ib[xb].astype(int)
        inter = (A[:, :, None] == B[:, None, :]).any(2).sum(1)
        out.append((inter.mean() / 8, (inter / (16 - inter)).mean(), len(common)))
    return out


def pooled_pop(trs, E=128, phase="gen"):
    acc = []
    for t in trs:
        if phase == "gen":
            c = np.stack([np.bincount(t.gen_ids[l].ravel(), minlength=E) for l in range(t.n_layer)]).astype(float)
        else:
            c = np.stack([np.bincount(t.prompt[l][1].ravel(), minlength=E) for l in range(t.n_layer)]).astype(float)
        acc.append(c / c.sum(1, keepdims=True).clip(1))
    return np.mean(acc, 0)


def jsd(p, q):
    """Jensen-Shannon distance (sqrt of divergence, base 2) per row, in [0,1]"""
    m = (p + q) / 2
    def kl(a, b):
        r = np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), 0)
        return r.sum(1)
    return np.sqrt((kl(p, m) + kl(q, m)) / 2)


def cov_n(p, fr):
    return int(np.searchsorted(np.cumsum(np.sort(p)[::-1]) / p.sum(), fr - 1e-12) + 1)


def gen_stats(trs):
    P = pooled_pop(trs)
    skew = {f"{int(fr*100)}": float(np.mean([cov_n(P[l], fr) for l in range(30)])) for fr in (.5, .8, .95)}
    def adj(g):  # mean fraction of a token's 8 experts also used by the previous token
        return np.mean((g[1:, :, None] == g[:-1, None, :]).any(2).sum(1) / 8)
    reuse = float(np.mean([np.mean([adj(t.gen_ids[l]) for l in range(30)]) for t in trs]))
    hit = {}
    for gb in (2, 4):
        n = int(gb * 1e9 // (30 * 3345408))
        hs = []
        for t in trs:
            m = np.stack([cachesim.lru(t.gen_ids[l], n) for l in range(30)])[:, 100:]
            hs.append(1 - m.mean() / 8)
        hit[f"lru_{gb}gb"] = float(np.mean(hs))
    return dict(skew=skew, adjacent_reuse=reuse, **hit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="q4_0-qat"); ap.add_argument("--b", default="abl-q4_k"); ap.add_argument("--control")
    a = ap.parse_args()
    A, B = load(a.a), load(a.b)
    names = sorted(set(A) & set(B))
    R = dict(a=a.a, b=a.b, prompts=names)
    same_len = {n: (A[n].n_prompt_tokens, B[n].n_prompt_tokens) for n in names}
    R["prompt_tokens"] = same_len
    ov = np.array([[x[0] for x in prompt_overlap(A[n], B[n])] for n in names])   # [prompts, layers]
    jac = np.array([[x[1] for x in prompt_overlap(A[n], B[n])] for n in names])
    R["prompt_overlap_per_layer"] = np.nanmean(ov, 0).tolist()
    R["prompt_jaccard_per_layer"] = np.nanmean(jac, 0).tolist()
    R["prompt_overlap_mean"] = float(np.nanmean(ov[:, :29]))
    R["prompt_overlap_by_prompt"] = {n: float(np.nanmean(ov[i, :29])) for i, n in enumerate(names)}
    # exact same expert set (all 8) fraction, layer-averaged
    if a.control:
        C = load(a.control)
        cn = sorted(set(A) & set(C))
        cov = np.array([[x[0] for x in prompt_overlap(A[n], C[n])] for n in cn])
        R["control"] = dict(tag=a.control, prompts=cn, overlap_per_layer=np.nanmean(cov, 0).tolist(), overlap_mean=float(np.nanmean(cov[:, :29])))
        sub = np.array([[x[0] for x in prompt_overlap(A[n], B[n])] for n in cn])
        R["control"]["ab_overlap_same_prompts"] = float(np.nanmean(sub[:, :29]))
    for ph in ("prompt", "gen"):
        pa, pb = pooled_pop(list(A.values()), phase=ph), pooled_pop(list(B.values()), phase=ph)
        j = jsd(pa, pb)
        R[f"{ph}_popularity_jsd_per_layer"] = j.tolist()
        # noise reference: JSD between two halves of A's prompts
        rng = np.random.default_rng(0); ks = list(A)
        refs = []
        for _ in range(20):
            rng.shuffle(ks)
            h = len(ks) // 2
            refs.append(jsd(pooled_pop([A[k] for k in ks[:h]], phase=ph), pooled_pop([A[k] for k in ks[h:]], phase=ph)))
        R[f"{ph}_popularity_jsd_halfsplit_ref_per_layer"] = np.mean(refs, 0).tolist()
    R["gen_stats"] = {a.a: gen_stats(list(A.values())), a.b: gen_stats(list(B.values()))}
    order = np.argsort(R["prompt_overlap_per_layer"][:29])
    R["layers_most_different_prompt_phase"] = [int(x) for x in order[:6]]
    R["layers_most_similar_prompt_phase"] = [int(x) for x in order[::-1][:6]]
    od = os.path.join(ROOT, "results/analysis"); os.makedirs(od, exist_ok=True)
    json.dump(R, open(f"{od}/compare-{a.a}-vs-{a.b}.json", "w"), indent=1, default=float)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "axes.grid": True, "grid.alpha": .3})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(range(29), [100 * x for x in R["prompt_overlap_per_layer"][:29]], "C3-o", ms=3, label=f"{a.a} vs {a.b}")
    if a.control:
        ax[0].plot(range(29), [100 * x for x in R["control"]["overlap_per_layer"][:29]], "C0--s", ms=3, label=f"control: {a.a} vs itself, different batch size")
    ax[0].set_xlabel("layer"); ax[0].set_ylabel("% of the 8 experts identical (same prompt token)"); ax[0].set_ylim(0, 102)
    ax[0].set_title("Prompt-phase routing agreement per layer"); ax[0].legend(fontsize=8)
    ax[1].plot(R["gen_popularity_jsd_per_layer"], "C3-o", ms=3, label=f"{a.a} vs {a.b}")
    ax[1].plot(R["gen_popularity_jsd_halfsplit_ref_per_layer"], "C0--s", ms=3, label="reference: two halves of the prompts, same model")
    ax[1].set_xlabel("layer"); ax[1].set_ylabel("Jensen-Shannon distance (0 = identical, 1 = disjoint)")
    ax[1].set_title("Generated-token popularity distance per layer"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "docs/img/abliterated-routing.png"), dpi=130)
    print(json.dumps({k: v for k, v in R.items() if not k.endswith("per_layer")}, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
