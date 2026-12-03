#!/usr/bin/env python3
"""Score table for tools/quality/tasks.py and ppl_big.py: accuracy per k with 95 % Wilson intervals, and the paired
comparison against k=8 on the same items (accuracy difference with a paired normal-approximation 95 % interval,
discordant counts, exact two-sided McNemar p). Writes results/quality/tasks_summary.json and prints markdown."""
import json, math, os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "results/quality")
KS = [8, 6, 4]
ROWS = [("mc", "multiple choice (all)", None), ("mc", "MMLU", "mmlu-"), ("mc", "ARC-Challenge", "arc-"),
        ("gsm", "GSM8K", None), ("code", "HumanEval", None)]


def wilson(x, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n)


def load(k, kind, prefix):
    p = f"{OUT}/tasks/k{k}/{kind}.jsonl"
    if not os.path.exists(p):
        return {}
    return {d["id"]: d for d in map(json.loads, open(p)) if prefix is None or d["id"].startswith(prefix)}


def ppl(k):
    p = f"{OUT}/ppl/big-k{k}.log"
    if not os.path.exists(p):
        return None
    t = open(p).read()
    r = {}
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", t) or re.search(r"Mean PPL\(Q\)\s*:\s*([\d.]+) ±\s*([\d.]+)", t)
    if m:
        r["ppl"], r["ppl_err"] = float(m.group(1)), float(m.group(2))
    for key, pat in (("kld", r"Mean\s+KLD:\s*([\d.]+) ±\s*([\d.]+)"), ("top1", r"Same top p:\s*([\d.]+) ±\s*([\d.]+)"),
                     ("ppl_base", r"Mean PPL\(base\)\s*:\s*([\d.]+) ±\s*([\d.]+)"),
                     ("ratio", r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([\d.]+) ±\s*([\d.]+)"),
                     ("ln_ratio", r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*(-?[\d.]+) ±\s*([\d.]+)")):
        m = re.search(pat, t)
        if m:
            r[key], r[key + "_err"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"over (\d+) chunks, n_ctx=(\d+)", t)
    if m:
        r["tokens_fed"], r["tokens_scored"] = int(m.group(1)) * int(m.group(2)), int(m.group(1)) * int(m.group(2)) // 2
    return r


def main():
    S = {"ppl": {k: ppl(k) for k in KS}, "tasks": {}}
    print("| set | k | correct / n | accuracy [95 % CI] | diff vs k=8 [95 % CI] | k8 only / k only right | McNemar p |")
    print("|---|---|---|---|---|---|---|")
    pooled = {k: {} for k in KS}
    for kind, name, prefix in ROWS:
        base = load(8, kind, prefix)
        for k in KS:
            r = load(k, kind, prefix)
            if not r:
                continue
            if prefix is None:
                pooled[k].update(r)
            x, n = sum(d["ok"] for d in r.values()), len(r)
            lo, hi = wilson(x, n)
            e = dict(correct=x, n=n, acc=x / n, ci=[lo, hi])
            extra = " | | | "
            if k != 8:
                ids = [i for i in r if i in base]
                b = sum(base[i]["ok"] and not r[i]["ok"] for i in ids)
                c = sum(r[i]["ok"] and not base[i]["ok"] for i in ids)
                m = len(ids)
                diff = (c - b) / m
                se = math.sqrt(max((b + c) / m - diff * diff, 0) / m)
                e.update(diff=diff, diff_ci=[diff - 1.96 * se, diff + 1.96 * se], k8_only=b, k_only=c, mcnemar_p=mcnemar(b, c))
                extra = f" | {100*diff:+.1f} [{100*(diff-1.96*se):+.1f}, {100*(diff+1.96*se):+.1f}] | {b} / {c} | {mcnemar(b, c):.2f}"
            S["tasks"].setdefault(name, {})[k] = e
            print(f"| {name} | {k} | {x} / {n} | {100*x/n:.1f} [{100*lo:.1f}, {100*hi:.1f}]{extra} |")
    for k in KS:  # all 290 items pooled
        r, base = pooled[k], pooled[8]
        if not r:
            continue
        x, n = sum(d["ok"] for d in r.values()), len(r)
        lo, hi = wilson(x, n)
        e = dict(correct=x, n=n, acc=x / n, ci=[lo, hi])
        extra = " | | | "
        if k != 8:
            b = sum(base[i]["ok"] and not r[i]["ok"] for i in r if i in base)
            c = sum(r[i]["ok"] and not base[i]["ok"] for i in r if i in base)
            diff = (c - b) / n
            se = math.sqrt(max((b + c) / n - diff * diff, 0) / n)
            e.update(diff=diff, diff_ci=[diff - 1.96 * se, diff + 1.96 * se], k8_only=b, k_only=c, mcnemar_p=mcnemar(b, c))
            extra = f" | {100*diff:+.1f} [{100*(diff-1.96*se):+.1f}, {100*(diff+1.96*se):+.1f}] | {b} / {c} | {mcnemar(b, c):.2f}"
        S["tasks"].setdefault("all items pooled", {})[k] = e
        print(f"| all items pooled | {k} | {x} / {n} | {100*x/n:.1f} [{100*lo:.1f}, {100*hi:.1f}]{extra} |")
    print()
    for k in KS:
        print("ppl", k, S["ppl"][k])
    json.dump(S, open(f"{OUT}/tasks_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
