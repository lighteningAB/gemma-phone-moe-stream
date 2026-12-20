#!/usr/bin/env python3
"""Is the set of useful experts the same for every roleplay character, and what would a smaller pool cost?

  roleplay.py PICKS_DIR [--general results/traces/abl-q4_k] [--out FILE.json] [--jobs 4]

PICKS_DIR holds the NPZ files of chat_trace.py, named <group>-<character>[-s<seed>].npz. Groups app and new (the app's own prompt)
form the test set; group short (another reply style, same characters as app) is only used as an extra check.
Everything chosen in advance (hot sets, slots per layer) comes from the OTHER characters, never from the one it is tested on.
Pools use the engine's rule: floor(MiB / (30 x 3,345,408 bytes)) slots per layer, LFU with counts halved every 64 tokens,
experts of the current token protected. Prompt batches bypass the pool in the engine, so only written tokens are replayed.
"""
import argparse, collections, glob, json, multiprocessing as mp, os, re, sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cachesim, tracelib  # noqa: E402

L, E = 30, 128
EXPERT = 3345408
POOLS = [1024, 1536, 2048, 3072, 4096]
GRID = [8, 10, 12, 14, 16, 18, 21, 24, 28, 32, 37, 42, 48, 56, 64, 80, 100, 128]


def slots(mib):
    return min(E, max(8, (mib << 20) // (L * EXPERT)))


def lfu(seq, n, prior=None, pin=()):
    """The engine's LFU. prior: starting counts; the pool then starts filled with the n best. pin: experts that keep a slot of their own."""
    pin = set(pin)
    n -= len(pin)
    cnt = [0.0] * E if prior is None else [float(x) for x in prior]
    last = {}
    if prior is not None:
        for i, e in enumerate([e for e in np.argsort(-np.asarray(prior), kind="stable").tolist() if e not in pin][:n]):
            last[e] = -1 - i
    misses = 0
    for t, row in enumerate(seq):
        if t and t % 64 == 0:
            cnt = [c * 0.5 for c in cnt]
        for e in row:
            if e in pin:
                continue
            cnt[e] += 1.0
            if e in last:
                last[e] = t
        for e in row:
            if e in pin or e in last:
                continue
            misses += 1
            if len(last) >= n:
                v = min((x for x in last if last[x] != t), key=lambda x: (cnt[x], last[x]), default=None)
                if v is None:
                    continue  # no free slot (only possible with pins): read, used, not kept
                del last[v]
            last[e] = t
    return misses


def counts(ids):
    """[layer, token, k] -> picks per expert [layer, expert]"""
    return np.stack([np.bincount(ids[l].ravel(), minlength=E) for l in range(L)]).astype(float)


def share(c):
    return c / np.maximum(c.sum(1, keepdims=True), 1)


def needed(c, q):
    s = np.cumsum(-np.sort(-share(c), axis=1), axis=1)
    return (s < q - 1e-12).sum(1) + 1


def allocate(curves, total):
    """Give out slots one grid step at a time to the layer that saves the most misses per slot (on the lower convex hull)."""
    hulls = []
    for c in curves:
        h = [0]
        while h[-1] < len(GRID) - 1:
            i = h[-1]
            h.append(max(range(i + 1, len(GRID)), key=lambda j: (c[i] - c[j]) / (GRID[j] - GRID[i])))
        hulls.append(h)
    at, left = [0] * L, total - L * GRID[0]
    steps = sorted(((-(c[h[i]] - c[h[i + 1]]) / (GRID[h[i + 1]] - GRID[h[i]]), l, i) for l, (c, h) in enumerate(zip(curves, hulls)) for i in range(len(h) - 1)))
    n = [GRID[0]] * L
    for _, l, i in steps:
        if i != at[l]:
            continue
        add = min(left, GRID[hulls[l][i + 1]] - n[l])
        n[l] += add
        left -= add
        if n[l] == GRID[hulls[l][i + 1]]:
            at[l] += 1
        if left == 0:
            break
    return n


def sim_layer(job):
    name, l, seq, prior, hot, n_by_pool = job
    rows = seq.tolist()
    out = {}
    for mib in POOLS:
        n = slots(mib)
        out[f"LFU (today)|{mib}"] = lfu(rows, n)
        out[f"LFU, started from roleplay set|{mib}"] = lfu(rows, n, prior=prior * 64)
        out[f"25% pinned + LFU|{mib}"] = lfu(rows, n, prior=prior * 64, pin=hot[: n // 4])
        out[f"50% pinned + LFU|{mib}"] = lfu(rows, n, prior=prior * 64, pin=hot[: n // 2])
        s = set(hot[:n])
        out[f"all pinned|{mib}"] = sum(e not in s for r in rows for e in r)
        out[f"LFU, slots per layer vary|{mib}"] = lfu(rows, n_by_pool[mib][l])
        out[f"LFU, both (start set + slots vary)|{mib}"] = lfu(rows, n_by_pool[mib][l], prior=prior * 64)
        out[f"LFU, 6 experts per token|{mib}"] = lfu([r[:6] for r in rows], n)
        out[f"perfect foresight (bound)|{mib}"] = int(cachesim.belady(seq.astype(int), n).sum())
    return name, l, out


def curve_job(job):
    name, l, rows = job
    return name, l, [lfu(rows, n) for n in GRID]


def block_job(job):
    rows, n = job
    return lfu(rows, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--general", default="results/traces/abl-q4_k")
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    chats = {}
    for f in sorted(glob.glob(f"{a.dir}/*.npz")):
        name = os.path.basename(f)[:-4]
        z = np.load(f)
        chats[name] = dict(group=name.split("-")[0], who=re.sub(r"^[^-]+-|-s\d+$", "", name), ids=z["ids"], w=z["w"].astype(np.float32), wr=z["writing"])
    main_ = [n for n, c in chats.items() if c["group"] in ("app", "new")]
    who = sorted({chats[n]["who"] for n in main_})
    res = {"chats": {n: [int(len(c["wr"])), int(c["wr"].sum())] for n, c in chats.items()}}
    print(f"{len(main_)} chats, {len(who)} characters, {sum(chats[n]['wr'].sum() for n in main_)} written and "
          f"{sum((~chats[n]['wr']).sum() for n in main_)} read tokens; extra: {len(chats) - len(main_)} short-style chats")
    gen = {}
    for f in sorted(glob.glob(f"{a.general}/*.trace.gz")):
        gen[os.path.basename(f)[:-9]] = tracelib.load(f).gen_ids
    Cgen = sum(share(counts(g)) for g in gen.values())

    W = {n: counts(c["ids"][:, c["wr"]]) for n, c in chats.items()}   # written tokens
    R = {n: counts(c["ids"][:, ~c["wr"]]) for n, c in chats.items()}  # read tokens
    per = lambda X, w: sum(X[n] for n in main_ if chats[n]["who"] == w)
    Wc, Rc = {w: per(W, w) for w in who}, {w: per(R, w) for w in who}

    print("\n## 1. Experts needed per layer (mean over layers, min-max)")
    fmt = lambda v: f"{np.mean(v):.0f} ({np.min(v)}-{np.max(v)})"
    res["needed"] = {}
    rows = [("writing, one chat (mean)", [W[n] for n in main_]), ("writing, all characters", [sum(Wc.values())]), ("reading, one chat (mean)", [R[n] for n in main_]),
            ("reading, all characters", [sum(Rc.values())]), ("both, all characters", [sum(Wc.values()) + sum(Rc.values())]),
            ("general prompts, one (mean)", [counts(g) for g in gen.values()]), ("general prompts, all", [sum(counts(g) for g in gen.values())])]
    for label, cs in rows:
        v = {"never": np.mean([(c == 0).sum(1) for c in cs], 0), **{str(q): np.mean([needed(c, q / 100) for c in cs], 0) for q in (50, 80, 95, 99)}}
        res["needed"][label] = {k: [round(float(y), 2) for y in x] for k, x in v.items()}
        print(f"{label:32s} never picked {fmt(np.round(v['never']))}  50% {fmt(np.round(v['50']))}  80% {fmt(np.round(v['80']))}  95% {fmt(np.round(v['95']))}  99% {fmt(np.round(v['99']))}")

    print("\n## 2. Same set for another character? (written tokens; set chosen on the other characters)")
    res["transfer"] = {}
    rng = np.random.default_rng(0)
    print("   N | own best N | other characters' N | general prompts' N | random | overlap of two characters' top N (chance)")
    for N in (10, 16, 21, 31, 42, 64, 80, 96, 112):
        own, oth, g, ov = [], [], [], []
        for w in who:
            s = share(Wc[w])
            rest = sum(share(Wc[x]) for x in who if x != w)
            top = lambda c: np.argsort(-c, axis=1, kind="stable")[:, :N]
            own.append(np.take_along_axis(s, top(s), 1).sum(1))
            oth.append(np.take_along_axis(s, top(rest), 1).sum(1))
            g.append(np.take_along_axis(s, top(Cgen), 1).sum(1))
            for x in who:
                if x < w:
                    A, B = top(s), top(share(Wc[x]))
                    ov.append([len(set(A[l]) & set(B[l])) / N for l in range(L)])
        r = dict(own=np.mean(own), other=np.mean(oth), other_worst_character=np.min(np.mean(oth, 1)), general=np.mean(g), random=N / E, overlap=np.mean(ov))
        res["transfer"][N] = {k: round(float(v), 4) for k, v in r.items()}
        print(f"{N:4d} | {r['own']:.1%} | {r['other']:.1%} (worst {r['other_worst_character']:.1%}) | {r['general']:.1%} | {r['random']:.1%} | {r['overlap']:.0%} ({N/E:.0%})")
    res["transfer_by_character_42"] = {}
    for w in who:
        rest = sum(share(Wc[x]) for x in who if x != w)
        t = np.argsort(-rest, axis=1, kind="stable")[:, :42]
        res["transfer_by_character_42"][w] = round(float(np.take_along_axis(share(Wc[w]), t, 1).sum(1).mean()), 4)
    print("share of picks in the others' top 42, by character:", res["transfer_by_character_42"])

    print("\nExperts never picked while writing, as characters are added (mean per layer over 50 orders), and picks the next character gives to them")
    nv = collections.defaultdict(list)
    for _ in range(50):
        o = list(rng.permutation(who))
        acc = np.zeros((L, E))
        for i, w in enumerate(o):
            if i:
                nv[i].append(((acc == 0).sum(1).mean(), (share(Wc[w]) * (acc == 0)).sum(1).mean()))
            acc += Wc[w]
    res["never_curve"] = {i: [round(float(x), 5) for x in np.mean(v, 0)] for i, v in nv.items()}
    print(res["never_curve"])
    allW = sum(Wc.values())
    nev = allW == 0
    nevrw = nev & (sum(Rc.values()) == 0)
    extra = {"reading the same chats": sum(Rc.values()), "short-style chats": sum((W[n] for n in chats if chats[n]["group"] == "short"), np.zeros((L, E))), "general prompts": sum(counts(g) for g in gen.values())}
    res["never_written"] = [int(x) for x in nev.sum(1)]
    res["never_at_all"] = [int(x) for x in nevrw.sum(1)]
    print(f"never picked while writing: {nev.sum()} of {L*E} (per layer {res['never_written']}); never picked at all: {nevrw.sum()}")
    for k, c in extra.items():
        res.setdefault("never_elsewhere", {})[k] = [int((nev & (c > 0)).sum()), round(float((share(c) * nev).sum(1).mean()), 5)]
        print(f"  of those, picked in {k}: {res['never_elsewhere'][k][0]}, {res['never_elsewhere'][k][1]:.2%} of its picks")

    print("\n## 3. Pools (hit rate on written tokens, mean of chats; misses per token)")
    with mp.Pool(a.jobs) as P:
        cur = collections.defaultdict(lambda: [None] * L)
        for n, l, v in P.imap_unordered(curve_job, [(n, l, chats[n]["ids"][l][chats[n]["wr"]].tolist()) for n in main_ for l in range(L)], 8):
            cur[n][l] = np.array(v) / W[n][l].sum()
        jobs, alloc = [], {}
        for n in main_:
            others = [x for x in main_ if chats[x]["who"] != chats[n]["who"]]
            mean = [np.mean([cur[x][l] for x in others], 0) for l in range(L)]
            alloc[n] = {m: allocate(mean, L * slots(m)) for m in POOLS}
            rest = sum(share(Wc[x]) for x in who if x != chats[n]["who"]) / (len(who) - 1)
            for l in range(L):
                jobs.append((n, l, chats[n]["ids"][l][chats[n]["wr"]], rest[l], np.argsort(-rest[l], kind="stable").tolist(), alloc[n]))
        tot = collections.defaultdict(lambda: collections.defaultdict(lambda: [0] * L))
        for n, l, o in P.imap_unordered(sim_layer, jobs, 4):
            for k, m in o.items():
                tot[k][n][l] = m
        res["pools"] = {}
        for k, d in tot.items():
            kk = 6 if "6 experts" in k else 8
            miss = np.mean([sum(v) / chats[n]["wr"].sum() for n, v in d.items()])
            hit = [1 - sum(v) / (chats[n]["wr"].sum() * kk * L) for n, v in d.items()]
            res["pools"][k] = dict(hit=round(float(np.mean(hit)), 4), worst_chat=round(float(min(hit)), 4), misses_per_token=round(float(miss), 1), mb_per_token=round(float(miss * EXPERT / 1e6), 1),
                                   hit_by_layer=[round(float(np.mean([1 - v[l] / (chats[n]["wr"].sum() * kk) for n, v in d.items()])), 3) for l in range(L)])
        names = list(dict.fromkeys(k.split("|")[0] for k in tot))
        print("policy | " + " | ".join(f"{m} MiB, {slots(m)} slots" for m in POOLS))
        for p in names:
            print(p, "|", " | ".join("{hit:.1%} {misses_per_token}".format(**res["pools"][f"{p}|{m}"]) for m in POOLS))
        res["slots_per_layer_example"] = alloc[main_[0]]
        print("slots per layer when they vary (one fold):", {m: alloc[main_[0]][m] for m in (2048, 4096)})
        g = {}
        for m in POOLS:
            r = P.map(block_job, [(t[l].tolist(), slots(m)) for t in gen.values() for l in range(L)], 8)
            r = np.array(r).reshape(len(gen), L).sum(1)
            g[m] = round(float(np.mean([1 - x / (t.shape[1] * 240) for x, t in zip(r, gen.values())])), 4)
        res["general_lfu"] = g
        print("for comparison, LFU on the 12 general prompts:", g)

        print("\n## 4. Blocking: keep N experts per layer, chosen on the other characters")
        res["block"] = {}
        for N in (64, 80, 96, 104, 112, 120):
            lost, lw, worst, js, tk, rl = [], [], [], [], [], []
            for n in main_:
                c = chats[n]
                rest = sum(share(Wc[x]) + share(Rc[x]) for x in who if x != c["who"])
                keep = np.zeros((L, E), bool)
                np.put_along_axis(keep, np.argsort(-rest, axis=1, kind="stable")[:, :N], True, 1)
                ok = np.stack([keep[l][c["ids"][l]] for l in range(L)])
                ww = c["w"] / c["w"].sum(2, keepdims=True)
                lost.append(1 - ok[:, c["wr"]].mean())
                rl.append(1 - ok[:, ~c["wr"]].mean())
                lw.append((ww * ~ok)[:, c["wr"]].sum(2).mean())
                worst.append((~ok[:, c["wr"]]).any(2).any(0).mean())
                tk.append(c["wr"].sum())
                if N in (64, 96):
                    for m in (1024, 2048):
                        js += [([[e for e in r if keep[l][e]] for r in c["ids"][l][c["wr"]].tolist()], slots(m)) for l in range(L)]
            r = dict(picks_lost=np.mean(lost), weight_lost=np.mean(lw), read_picks_lost=np.mean(rl), tokens_touched=np.mean(worst), file_gb_saved=(E - N) * L * EXPERT / 1e9)
            if js:
                x = np.array(P.map(block_job, js, 8)).reshape(len(main_), 2, L).sum(2)
                r["misses_per_token_1024"], r["misses_per_token_2048"] = (x / np.array(tk)[:, None]).mean(0)
            res["block"][N] = {k: round(float(v), 4) for k, v in r.items()}
            print(N, res["block"][N])
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
