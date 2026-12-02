#!/usr/bin/env python3
"""Routing analysis + expert-cache simulation for the trace corpus.

  .venv/bin/python tools/trace/analyze.py [--tag q4_0-qat] [--workers 8]

Reads results/traces/<tag>/*.trace.gz (+ manifest.json for the kind of each prompt), writes
results/analysis/<tag>.json, results/analysis/<tag>-tables.md and docs/img/*.png.
Train/test discipline: everything that is learned from traces (pinned hot sets, popularity and
cross-layer predictors) is learned from the traces of the OTHER prompt kinds (leave-one-kind-out).
"""
import argparse, glob, json, multiprocessing as mp, os, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cachesim, tracelib  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXPERT_BYTES = 3_345_408
GB = 1e9
BUDGETS = [1, 2, 4, 6, 8, 10]
WARM_FROM = 100          # tokens ignored for the "warm" statistics
PRED_K = [8, 16, 24, 32]
POLICIES = ["LRU", "LFU", "LFU-aging", "pinned", "pinned+LRU", "Belady"]
CORPUS = {}              # name -> dict(kind, tr)
HOT = {}                 # kind -> int array [L, E] popularity rank order (from other kinds)


def slots(gb, L=30):
    return int(gb * GB // (L * EXPERT_BYTES))


# ----------------------------------------------------------------------------- loading
def load_corpus(tag):
    d = os.path.join(ROOT, "results/traces", tag)
    man = json.load(open(os.path.join(d, "manifest.json")))
    for f in sorted(glob.glob(d + "/*.trace.gz")):
        name = os.path.basename(f)[: -len(".trace.gz")]
        if name in man:
            CORPUS[name] = dict(kind=man[name]["kind"], tr=tracelib.load(f))
    return man


def onehot(ids, E):
    oh = np.zeros((len(ids), E), bool)
    oh[np.arange(len(ids))[:, None], ids.astype(np.int64)] = True
    return oh


def pop_counts(names, E=128, phase="gen"):
    """per-layer popularity (selection share), equal weight per trace. [L, E]"""
    acc = None
    for n in names:
        tr = CORPUS[n]["tr"]
        if phase == "gen":
            c = np.stack([np.bincount(tr.gen_ids[l].ravel(), minlength=E) for l in range(tr.n_layer)]).astype(float)
        else:
            c = np.stack([np.bincount(tr.prompt[l][1].ravel(), minlength=E) for l in range(tr.n_layer)]).astype(float)
        c /= c.sum(1, keepdims=True).clip(1)
        acc = c if acc is None else acc + c
    return acc / len(names)


def kinds():
    return sorted({v["kind"] for v in CORPUS.values()})


def names_of(kind=None, other_than=None):
    return [n for n, v in CORPUS.items() if (kind is None or v["kind"] == kind) and (other_than is None or v["kind"] != other_than)]


# ----------------------------------------------------------------------------- 1. skew / stability
def coverage_n(p, fr):
    """experts needed to cover fraction fr of selections, for a popularity vector p"""
    c = np.cumsum(np.sort(p)[::-1]) / p.sum()
    return int(np.searchsorted(c, fr - 1e-12) + 1)


def skew():
    out = {}
    for label, names in [("all", names_of())] + [(k, names_of(k)) for k in kinds()]:
        P = pop_counts(names)
        out[label] = {f"{int(fr*100)}": [coverage_n(P[l], fr) for l in range(P.shape[0])] for fr in (.5, .8, .95)}
    # per-trace (each prompt alone)
    per = {}
    for n in CORPUS:
        P = pop_counts([n])
        per[n] = {f"{int(fr*100)}": float(np.mean([coverage_n(P[l], fr) for l in range(P.shape[0])])) for fr in (.5, .8, .95)}
    return out, per


def stability(Ns=(16, 32, 64)):
    ks = kinds()
    P = {k: pop_counts(names_of(k)) for k in ks}
    res = {}
    for N in Ns:
        ov, cov = [], []
        for a in ks:
            for b in ks:
                if a == b:
                    continue
                top = np.argsort(-P[a], axis=1)[:, :N]
                ov.append(np.mean([len(set(top[l]) & set(np.argsort(-P[b][l])[:N])) / N for l in range(30)]))
                cov.append(np.mean([P[b][l][top[l]].sum() for l in range(30)]))  # share of kind b selections covered by a's top-N
        res[N] = dict(overlap=float(np.mean(ov)), overlap_min=float(np.min(ov)), coverage=float(np.mean(cov)),
                      coverage_min=float(np.min(cov)), chance_overlap=N / 128)
    # prompt-phase popularity vs gen-phase popularity (layers 0..28)
    Pg, Pp = pop_counts(names_of()), pop_counts(names_of(), phase="prompt")
    pg = {}
    for N in Ns:
        pg[N] = float(np.mean([len(set(np.argsort(-Pg[l])[:N]) & set(np.argsort(-Pp[l])[:N])) / N for l in range(29)]))
    res["prompt_vs_gen_overlap"] = pg
    # coverage of the gen distribution by the top-N of the same data (in-sample upper bound)
    res["self_coverage"] = {N: float(np.mean([np.sort(Pg[l])[::-1][:N].sum() for l in range(30)])) for N in Ns}
    return res, Pg


# ----------------------------------------------------------------------------- 2. reuse
WINDOWS = [1, 2, 4, 8, 16]


def reuse_seq(ids, E, rng):
    """ids [T,k] -> dict W -> (observed, uniform chance, shuffled-token chance), means over t>=16"""
    T, k = ids.shape
    oh = onehot(ids, E)
    cs = np.vstack([np.zeros((1, E), int), np.cumsum(oh, 0)])
    out = {}
    t = np.arange(16, T)
    if len(t) < 10:
        return None
    for W in WINDOWS:
        win = (cs[t] - cs[t - W]) > 0
        obs = (oh[t] & win).sum(1) / k
        uni = win.sum(1) / E
        idx = rng.integers(0, T, size=(len(t), W))
        sh = np.zeros_like(win)
        for j in range(W):
            sh |= oh[idx[:, j]]
        shuf = (oh[t] & sh).sum(1) / k
        out[W] = (obs.mean(), uni.mean(), shuf.mean())
    return out


def reuse():
    rng = np.random.default_rng(0)
    res = {"gen": {W: [] for W in WINDOWS}, "prompt": {W: [] for W in WINDOWS}}
    per_layer = {"gen": np.zeros(30), "prompt": np.full(30, np.nan)}
    cnt = np.zeros(30)
    for n, v in CORPUS.items():
        tr = v["tr"]
        for l in range(tr.n_layer):
            r = reuse_seq(tr.gen_ids[l], tr.n_expert, rng)
            if r:
                for W in WINDOWS:
                    res["gen"][W].append(r[W])
                per_layer["gen"][l] += r[1][0]
                cnt[l] += 1
            if l < 29:
                r = reuse_seq(tr.prompt[l][1], tr.n_expert, rng)
                if r:
                    for W in WINDOWS:
                        res["prompt"][W].append(r[W])
    per_layer["gen"] /= cnt
    # prompt per layer
    pl = np.zeros(29); pc = 0
    for n, v in CORPUS.items():
        tr = v["tr"]
        pl += [reuse_seq(tr.prompt[l][1], tr.n_expert, rng)[1][0] for l in range(29)]; pc += 1
    per_layer["prompt"][:29] = pl / pc
    out = {ph: {W: dict(zip(("observed", "uniform", "shuffled"), np.mean(res[ph][W], 0).tolist())) for W in WINDOWS} for ph in res}
    # per-kind adjacent reuse in gen
    out["gen_by_kind"] = {k: float(np.mean([np.mean([reuse_seq(CORPUS[n]["tr"].gen_ids[l], 128, rng)[1][0] for l in range(30)]) for n in names_of(k)])) for k in kinds()}
    return out, per_layer


# ----------------------------------------------------------------------------- 3. weight mass
def weight_mass():
    res = {}
    for ph in ("gen", "prompt"):
        acc = np.zeros((30, 8)); cnt = np.zeros(30); n90 = []
        for v in CORPUS.values():
            tr = v["tr"]
            for l in range(30):
                w = tr.gen_w[l] if ph == "gen" else tr.prompt[l][2]
                if ph == "prompt" and l == 29:
                    continue
                w = -np.sort(-w, axis=1)
                w = w / w.sum(1, keepdims=True)
                acc[l] += np.cumsum(w, 1).mean(0) * len(w); cnt[l] += len(w)
                c = np.cumsum(w, 1)
                n90.append(((c < 0.9).sum(1) + 1).mean())
        per_layer = acc / cnt[:, None].clip(1)
        ok = cnt > 0
        tot = (acc[ok].sum(0)) / cnt[ok].sum()
        res[ph] = dict(top={m: float(tot[m - 1]) for m in (1, 2, 4, 6, 8)},
                       per_layer_top4=per_layer[:, 3].tolist(), per_layer_top2=per_layer[:, 1].tolist(),
                       mean_experts_for_90pct=float(np.mean(n90)))
    return res


# ----------------------------------------------------------------------------- 4. cache sim
def _hot(kind):
    if kind not in HOT:
        HOT[kind] = np.argsort(-pop_counts(names_of(other_than=kind)), axis=1)
    return HOT[kind]


def sim_job(args):
    name, pol, gb = args
    tr = CORPUS[name]["tr"]
    kind = CORPUS[name]["kind"]
    n = slots(gb)
    L, T, _ = tr.gen_ids.shape
    out = np.zeros((L, T), np.int32)
    if pol == "global-LRU":
        return args, cachesim.global_lru(tr.gen_ids, n)
    hot = _hot(kind)
    for l in range(L):
        s = tr.gen_ids[l]
        if pol == "LRU": m = cachesim.lru(s, n)
        elif pol == "LFU": m = cachesim.lfu(s, n)
        elif pol == "LFU-aging": m = cachesim.lfu(s, n, aging_every=64)
        elif pol == "pinned": m = cachesim.pinned(s, n, hot[l])
        elif pol == "pinned+LRU": m = cachesim.pinned_lru(s, n, hot[l], 0.5)
        elif pol == "pinned-prompt":
            pp = tr.prompt[l][1]
            h = np.argsort(-np.bincount(pp.ravel(), minlength=128), kind="stable") if l < 29 else hot[l]
            m = cachesim.pinned(s, n, h)
        elif pol == "pinned-oracle": m = cachesim.pinned(s, n, np.argsort(-np.bincount(s.ravel(), minlength=128)))
        elif pol == "Belady": m = cachesim.belady(s, n)
        out[l] = m
    return args, out


def run_sims(pool):
    pols = POLICIES + ["pinned-prompt", "pinned-oracle", "global-LRU"]
    jobs = [(n, p, gb) for n in CORPUS for p in pols for gb in BUDGETS]
    res = {}
    for a, m in pool.imap_unordered(sim_job, jobs, chunksize=1):
        res[a] = m
    return res


def summarise_sims(res):
    """equal weight per trace. cold = whole generation from an empty cache, warm = tokens >= WARM_FROM"""
    pols = POLICIES + ["pinned-prompt", "pinned-oracle", "global-LRU"]
    tab = {}
    for p in pols:
        tab[p] = {}
        for gb in BUDGETS:
            cold, warm, mpt, per_layer = [], [], [], []
            for n in CORPUS:
                m = res[(n, p, gb)]
                T = m.shape[1]
                cold.append(1 - m.sum() / (m.shape[0] * T * 8))
                w = m[:, WARM_FROM:]
                warm.append(1 - w.sum() / (w.size * 8))
                mpt.append(w.sum(0).mean())
                per_layer.append(1 - w.mean(1) / 8)
            tab[p][gb] = dict(slots=slots(gb), hit_cold=float(np.mean(cold)), hit_warm=float(np.mean(warm)),
                              miss_per_token=float(np.mean(mpt)), mb_per_token=float(np.mean(mpt) * EXPERT_BYTES / 1e6),
                              hit_warm_per_layer=np.mean(per_layer, 0).tolist())
    # by kind at 4 GB
    bykind = {}
    for p in POLICIES:
        bykind[p] = {k: float(np.mean([1 - res[(n, p, 4)][:, WARM_FROM:].mean() / 8 for n in names_of(k)])) for k in kinds()}
    # drift over time in the long generation (hit rate per 250-token bin, 4 GB)
    drift = {}
    if "long-gen" in CORPUS:
        for p in ("LRU", "pinned", "LFU-aging", "Belady"):
            m = res[("long-gen", p, 4)]
            drift[p] = [float(1 - m[:, a:a + 250].mean() / 8) for a in range(0, m.shape[1] - 249, 250)]
    return tab, bykind, drift


# ----------------------------------------------------------------------------- 5. predictors
def pred_job(name):
    tr = CORPUS[name]["tr"]
    kind = CORPUS[name]["kind"]
    others = names_of(other_than=kind)
    pop = pop_counts(others)                               # [L,E]
    # cross-layer conditional: P(e at layer l | e' at layer l-1 in the same token)
    C = np.zeros((30, 128, 128))
    for n in others:
        g = CORPUS[n]["tr"].gen_ids
        for l in range(1, 30):
            a, b = g[l - 1].astype(int), g[l].astype(int)
            np.add.at(C[l], (a[:, :, None].repeat(8, 2).ravel(), b[:, None, :].repeat(8, 1).ravel()), 1)
    C /= C.sum(2, keepdims=True).clip(1)
    rng = np.random.default_rng(1)
    preds = ["recency", "union2", "union4", "popularity", "prev+pop", "crosslayer", "prev+cross", "selfhist", "selfhist+prompt", "random"]
    xs = (19, 39)  # 2 GB, 4 GB
    acc_all = {p: np.zeros(len(PRED_K)) for p in preds}
    acc_miss = {x: {p: np.zeros(len(PRED_K)) for p in preds} for x in xs}
    n_all = 0; n_miss = {x: 0 for x in xs}
    T = tr.gen_ids.shape[1]
    for l in range(30):
        ids = tr.gen_ids[l].astype(np.int64)
        oh = onehot(ids, 128)
        cs = np.vstack([np.zeros((1, 128)), np.cumsum(oh, 0)])
        t = np.arange(1, T)
        # scores before token t
        last = np.full((T, 128), -1.0)
        cur = np.full(128, -1.0)
        for tt in range(T):
            last[tt] = cur
            cur[ids[tt]] = tt + (8 - np.arange(8)) / 16
        sc = {}
        sc["recency"] = np.where(last >= 0, last, -np.inf)
        for W, nm in ((2, "union2"), (4, "union4")):
            cnt = cs[np.arange(T)] - cs[np.maximum(np.arange(T) - W, 0)]
            sc[nm] = np.where(cnt > 0, cnt + (last >= 0) * last / (T + 1) , -np.inf)
        jit = rng.random((T, 128)) * 1e-6
        sc["popularity"] = pop[l][None, :] + jit
        prev = np.vstack([np.zeros((1, 128), bool), oh[:-1]])
        sc["prev+pop"] = prev * 10.0 + pop[l][None, :] + jit
        cross = C[l][ids.reshape(-1)].reshape(T, 8, 128).sum(1) if l > 0 else np.tile(pop[l], (T, 1))
        sc["crosslayer"] = cross + jit * 1e-3
        sc["prev+cross"] = prev * 10.0 + cross + jit * 1e-3
        # decayed own-history popularity (0.98/token), optionally primed with the prompt-phase popularity
        hist = np.zeros((T, 128)); h = np.zeros(128)
        for tt in range(T):
            hist[tt] = h
            h = h * 0.98; h[ids[tt]] += 1
        sc["selfhist"] = hist + jit
        pp = tr.prompt[l][1].astype(int).ravel()
        prior = np.bincount(pp, minlength=128) / max(len(pp) / 8, 1) if l < 29 else np.zeros(128)
        sc["selfhist+prompt"] = hist + 25.0 * prior[None, :] + jit  # prompt prior worth ~25 tokens of history
        sc["random"] = rng.random((T, 128))
        cached = {x: np.zeros((T, 128), bool) for x in xs}
        gens = {x: cachesim.lru_state_iter(tr.gen_ids[l], x) for x in xs}
        for x in xs:
            for tt, c in gens[x]:
                if c:
                    cached[x][tt, list(c.keys())] = True
        S = oh
        rows = np.arange(1, T)
        def recall(score, mask, target):
            s = np.where(mask, score, -np.inf)[rows]
            order = np.argsort(-s, axis=1)[:, :max(PRED_K)]
            vals = np.take_along_axis(s, order, 1)
            hit = np.take_along_axis(target[rows], order, 1) & np.isfinite(vals)
            return np.array([hit[:, :k].sum() for k in PRED_K], float)
        allmask = np.ones((T, 128), bool)
        n_all += len(rows) * 8
        for p in preds:
            acc_all[p] += recall(sc[p], allmask, S)
        for x in xs:
            miss = S & ~cached[x]
            n_miss[x] += miss[rows].sum()
            for p in preds:
                acc_miss[x][p] += recall(sc[p], ~cached[x], miss)
    return dict(kind=kind, n_all=n_all, n_miss=n_miss,
                all={p: acc_all[p].tolist() for p in preds},
                miss={x: {p: acc_miss[x][p].tolist() for p in preds} for x in xs})


def summarise_preds(outs):
    preds = list(outs[0]["all"].keys())
    na = sum(o["n_all"] for o in outs)
    res = {"all": {p: (sum(np.array(o["all"][p]) for o in outs) / na).tolist() for p in preds}, "miss": {}, "n_miss_per_token_layer": {}}
    for x in outs[0]["miss"]:
        nm = sum(o["n_miss"][x] for o in outs)
        res["miss"][x] = {p: (sum(np.array(o["miss"][x][p]) for o in outs) / nm).tolist() for p in preds}
        res["n_miss_per_token_layer"][x] = float(nm / (na / 8))
    return res


# ----------------------------------------------------------------------------- tables / plots
def md_tables(R):
    L = []
    t = R["cache"]
    for key, title, fmt in (("hit_warm", f"Warm hit rate (%), tokens >= {WARM_FROM}", lambda v: f"{100*v:.1f}"),
                            ("hit_cold", "Cold-start hit rate (%), whole generation from an empty cache", lambda v: f"{100*v:.1f}"),
                            ("miss_per_token", "Warm expert misses per token (all 30 layers; 240 selections/token)", lambda v: f"{v:.1f}"),
                            ("mb_per_token", "Warm flash bytes read per token (MB)", lambda v: f"{v:.0f}")):
        L.append(f"\n**{title}**\n\n| policy | " + " | ".join(f"{g} GB ({slots(g)} slots)" for g in BUDGETS) + " |\n|---|" + "---|" * len(BUDGETS))
        for p in t:
            L.append(f"| {p} | " + " | ".join(fmt(t[p][g][key]) for g in BUDGETS) + " |")
    L.append("\n**Storage-limited decode ceiling, tokens/s = B / bytes-per-token (warm, demand fetch only, no prefetch overlap)**\n")
    L.append("| policy | budget | MB/token | 0.5 GB/s | 1 GB/s | 2 GB/s |\n|---|---|---|---|---|---|")
    for p in ("LRU", "LFU-aging", "pinned+LRU", "Belady"):
        for g in BUDGETS:
            mb = t[p][g]["mb_per_token"]
            L.append(f"| {p} | {g} GB | {mb:.0f} | " + " | ".join(f"{b*1000/mb:.1f}" for b in (0.5, 1, 2)) + " |")
    P = R["predictors"]
    for nm, d in (("all 8 needed experts", P["all"]), ("misses vs 2 GB LRU pool (19 slots)", P["miss"][19]), ("misses vs 4 GB LRU pool (39 slots)", P["miss"][39])):
        L.append(f"\n**Predictor recall (%), {nm}**\n\n| predictor | " + " | ".join(f"k={k}" for k in PRED_K) + " |\n|---|" + "---|" * len(PRED_K))
        for p, v in d.items():
            L.append(f"| {p} | " + " | ".join(f"{100*x:.1f}" for x in v) + " |")
    for x in (19, 39):
        nm = P["n_miss_per_token_layer"][x]
        L.append(f"\nMisses per token per layer at {x} slots: {nm:.2f}. Precision of prefetch (share of prefetched experts that were needed misses) = recall * {nm:.2f} / k.")
    return "\n".join(L)


def plots(R, per_layer_reuse, Pg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.size": 10,
                         "axes.grid": True, "grid.alpha": 0.3})
    img = os.path.join(ROOT, "docs/img"); os.makedirs(img, exist_ok=True)
    t = R["cache"]
    # 1 hit rate vs cache size
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    sty = {"LRU": "C0-o", "LFU": "C1-s", "LFU-aging": "C2-^", "pinned": "C3-v", "pinned-prompt": "C6-p", "pinned+LRU": "C4-D", "Belady": "k--x", "global-LRU": "C5:o"}
    xs = BUDGETS + [12.8]
    for a, key, ttl in ((ax[0], "hit_warm", "warm (tokens >= %d)" % WARM_FROM), (ax[1], "hit_cold", "cold start (empty cache at token 0)")):
        for p, s in sty.items():
            ys = [100 * t[p][g][key] for g in BUDGETS]
            a.plot(BUDGETS + [12.8], ys + [100], s, label=p, ms=4)
        a.set_xlabel("expert pool size (GB, decimal; 12.8 GB = all experts)"); a.set_ylabel("expert hit rate (% of selections)")
        a.set_title("Hit rate vs pool size, " + ttl); a.set_ylim(0, 102)
        sec = a.secondary_xaxis("top", functions=(lambda g: g * GB / (30 * EXPERT_BYTES), lambda s: s * 30 * EXPERT_BYTES / GB))
        sec.set_xlabel("slots per layer (of 128)")
    ax[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(img + "/cache-hit-rate.png", dpi=130); plt.close(fig)
    # 2 popularity heatmap
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.3, 1]})
    im = ax[0].imshow(100 * Pg, aspect="auto", cmap="viridis", interpolation="nearest")
    ax[0].set_xlabel("expert id"); ax[0].set_ylabel("layer"); ax[0].set_title("Selection share per expert (%), generated tokens, all prompts")
    fig.colorbar(im, ax=ax[0], label="% of that layer's selections (uniform = 0.78)")
    cum = np.cumsum(-np.sort(-Pg, axis=1), axis=1) * 100
    im2 = ax[1].imshow(cum, aspect="auto", cmap="magma_r", vmin=0, vmax=100, interpolation="nearest")
    ax[1].set_xlabel("number of most popular experts kept (rank)"); ax[1].set_ylabel("layer")
    ax[1].set_title("Cumulative coverage (%) of selections")
    fig.colorbar(im2, ax=ax[1], label="% of selections covered")
    fig.tight_layout(); fig.savefig(img + "/popularity-heatmap.png", dpi=130); plt.close(fig)
    # 3 reuse
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ru = R["reuse"]
    for ph, c in (("gen", "C0"), ("prompt", "C1")):
        ax[0].plot(WINDOWS, [100 * ru[ph][W]["observed"] for W in WINDOWS], c + "-o", label=f"{ph} observed")
        ax[0].plot(WINDOWS, [100 * ru[ph][W]["shuffled"] for W in WINDOWS], c + "--", label=f"{ph} shuffled-token baseline")
    ax[0].plot(WINDOWS, [100 * ru["gen"][W]["uniform"] for W in WINDOWS], "k:", label="uniform-random chance")
    ax[0].set_xscale("log", base=2); ax[0].set_xticks(WINDOWS); ax[0].set_xticklabels(WINDOWS)
    ax[0].set_xlabel("window: previous tokens considered (tokens)"); ax[0].set_ylabel("% of a token's 8 experts found in window")
    ax[0].set_title("Expert reuse vs window"); ax[0].legend(fontsize=8); ax[0].set_ylim(0, 100)
    ax[1].plot(per_layer_reuse["gen"] * 100, "C0-o", ms=3, label="generated tokens")
    ax[1].plot(per_layer_reuse["prompt"] * 100, "C1-o", ms=3, label="prompt tokens")
    ax[1].axhline(100 * 8 / 128, color="k", ls=":", label="uniform chance (6.25%)")
    ax[1].set_xlabel("layer"); ax[1].set_ylabel("% of experts also used by previous token"); ax[1].set_title("Adjacent-token reuse by layer"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(img + "/reuse-vs-window.png", dpi=130); plt.close(fig)
    # 4 predictors
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    P = R["predictors"]
    sty = {"recency": "C0-o", "union2": "C1--s", "union4": "C2--^", "popularity": "C3-v", "prev+pop": "C4-D", "crosslayer": "C5-x", "prev+cross": "C6-*", "selfhist": "C7-P", "selfhist+prompt": "C8-X", "random": "k:"}
    for a, data, ttl in ((ax[0], P["all"], "all 8 needed experts"), (ax[1], P["miss"][19], "experts missing from 2 GB LRU pool (19 slots)"),
                         (ax[2], P["miss"][39], "experts missing from 4 GB LRU pool (39 slots)")):
        for p, s in sty.items():
            a.plot(PRED_K, [100 * v for v in data[p]], s, label=p, ms=5)
        a.set_xlabel("experts prefetched per layer per token (k)"); a.set_title("Recall of " + ttl, fontsize=9); a.set_xticks(PRED_K)
    ax[0].set_ylabel("recall (% of target experts prefetched)"); ax[0].legend(fontsize=8)
    ax[0].set_ylim(0, 100)
    fig.tight_layout(); fig.savefig(img + "/predictor-recall.png", dpi=130); plt.close(fig)
    # 5 weight mass
    fig, ax = plt.subplots(figsize=(6, 4))
    wm = R["weight_mass"]
    for ph, c in (("gen", "C0"), ("prompt", "C1")):
        ax.plot(range(1, 9), [100 * wm[ph]["top"].get(m, np.nan) if m in wm[ph]["top"] else np.nan for m in range(1, 9)], c + "-o", label=ph)
    ax.set_xlabel("number of top-weighted experts kept (of 8)"); ax.set_ylabel("share of router weight (%)"); ax.legend(); ax.set_title("Router weight carried by top-m experts")
    fig.tight_layout(); fig.savefig(img + "/weight-mass.png", dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q4_0-qat")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    man = load_corpus(a.tag)
    R = dict(corpus={n: dict(kind=v["kind"], prompt_tokens=v["tr"].n_prompt_tokens, gen_tokens=v["tr"].gen_ids.shape[1]) for n, v in CORPUS.items()})
    R["gen_tokens_by_kind"] = {k: sum(v["tr"].gen_ids.shape[1] for v in CORPUS.values() if v["kind"] == k) for k in kinds()}
    R["skew"], R["skew_per_trace"] = skew()
    R["stability"], Pg = stability()
    R["reuse"], plr = reuse()
    R["weight_mass"] = weight_mass()
    R["working_set"] = {str(T): float(np.mean([np.mean([len(np.unique(v["tr"].gen_ids[l][:T])) for l in range(30)])
                                               for v in CORPUS.values() if v["tr"].gen_ids.shape[1] >= T])) for T in (50, 100, 200, 400)}
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers) as pool:
        res = run_sims(pool)
        R["cache"], R["cache_by_kind_4gb"], R["drift_long_gen_4gb"] = summarise_sims(res)
        outs = list(pool.imap_unordered(pred_job, list(CORPUS), chunksize=1))
    R["predictors"] = summarise_preds(outs)
    od = os.path.join(ROOT, "results/analysis"); os.makedirs(od, exist_ok=True)
    json.dump(R, open(f"{od}/{a.tag}.json", "w"), indent=1, default=float)
    open(f"{od}/{a.tag}-tables.md", "w").write(md_tables(R))
    if a.tag == "q4_0-qat":
        plots(R, plr, Pg)
    print("done")


if __name__ == "__main__":
    main()
