#!/usr/bin/env python3
"""Summarise GGML_OP_PROFILE output (the `opprof:` lines on stderr) into the decode-token breakdown.

usage: summarize.py STDERR [STDERR ...]      (several files: per-group mean over the files)
       summarize.py --tasks TASKS_TSV        (bench/device_run.sh WD_TASKS=1: which cores the busy threads ran on)

Groups (ms per decoded token, thread 0 wall time = op + the barrier after it):
  expert gate_up / expert down : MUL_MAT_ID on the routed experts
  shared expert                : ffn_gate / ffn_up / ffn_down
  router                       : ffn_gate_inp + ARGSORT + SOFT_MAX (+ the small ops around the top-k are in "other")
  attention                    : attn_q/k/v/output + FLASH_ATTN_EXT + ROPE
  kick+join                    : MAP_CUSTOM* (slot assignment, queueing the reads, waiting for them)
  output head                  : MUL_MAT on token_embd (logits)
  other                        : norms, adds, scales, everything else
"""
import collections
import re
import sys

LINE = re.compile(r"opprof: (\w+) op_ms=([\d.]+) barrier_ms=([\d.]+) n=([\d.]+) key=(.*)")
HEAD = re.compile(r"opprof: (\w+) graphs=(\d+) graph_ms_avg=([\d.]+)")
ORDER = ["expert gate_up", "expert down", "shared expert", "router", "attention", "kick+join", "output head", "other"]


def group(key):
    if key.startswith("MUL_MAT_ID"):
        return "expert gate_up" if "gate_up" in key else "expert down" if "down" in key else "other"
    if key.startswith("MUL_MAT:"):
        w = key.split(":", 2)[2]
        if "gate_inp" in w:
            return "router"
        if w.startswith("ffn_"):
            return "shared expert"
        if w.startswith("attn_"):
            return "attention"
        if "token_embd" in w or w.startswith("output"):
            return "output head"
        return "other"
    if key in ("ARGSORT", "SOFT_MAX", "TOP_K"):
        return "router"
    if key in ("FLASH_ATTN_EXT", "ROPE"):
        return "attention"
    if key.startswith("MAP_CUSTOM"):
        return "kick+join"
    return "other"


def parse(path, table="decode"):
    g = collections.Counter()
    b = collections.Counter()
    total = None
    for line in open(path, errors="replace"):
        m = HEAD.search(line)
        if m and m.group(1) == table:
            total = float(m.group(3))
        m = LINE.search(line)
        if m and m.group(1) == table:
            g[group(m.group(5))] += float(m.group(2)) + float(m.group(3))
            b[group(m.group(5))] += float(m.group(3))
    return total, g, b


def tasks(path):
    """per thread: CPU seconds and the share of samples on each core, for threads that used > 5% of the busiest."""
    first, last, cores = {}, {}, collections.defaultdict(collections.Counter)
    for line in open(path):
        f = line.split()
        if len(f) != 5:
            continue
        tid, ticks, cpu = f[1], int(f[2]) + int(f[3]), int(f[4])
        if tid in last and ticks > last[tid]:  # ran since the previous sample
            cores[tid][cpu] += 1
        first.setdefault(tid, ticks)
        last[tid] = ticks
    used = {t: last[t] - first[t] for t in last}
    top = max(used.values() or [1])
    tot = collections.Counter()
    for t in sorted(used, key=used.get, reverse=True):
        if used[t] < 0.05 * top:
            continue
        n = sum(cores[t].values()) or 1
        print(f"tid {t}: {used[t]/100:6.1f} cpu-s  cores " + " ".join(f"{c}:{100*k/n:.0f}%" for c, k in sorted(cores[t].items())))
        tot.update(cores[t])
    n = sum(tot.values()) or 1
    print("busy samples by core: " + " ".join(f"{c}:{100*k/n:.0f}%" for c, k in sorted(tot.items())))


def keys(paths, top=25):
    """per op key (op type, plus the weight name for matmuls): decode ms/token and barrier part, mean over files"""
    t, b = collections.Counter(), collections.Counter()
    n = 0
    for p in paths:
        seen = False
        for line in open(p, errors="replace"):
            m = LINE.search(line)
            if m and m.group(1) == "decode":
                seen = True
                k = m.group(5)
                if k.startswith("MUL_MAT:") or k.startswith("MUL_MAT_ID:"):
                    k = k.split(":")[0] + ":" + re.sub(r"[.-]\d+", "", k.split(":", 2)[-1])
                t[k] += float(m.group(2)) + float(m.group(3))
                b[k] += float(m.group(3))
        n += seen
    n = n or 1
    print(f"{'key':40} {'ms/token':>9} {'barrier':>8}   (n={n} runs)")
    for k, v in t.most_common(top):
        print(f"{k[:40]:40} {v / n:9.2f} {b[k] / n:8.2f}")


def main():
    if sys.argv[1:2] == ["--tasks"]:
        return tasks(sys.argv[2])
    if sys.argv[1:2] == ["--keys"]:
        return keys(sys.argv[2:])
    runs = [parse(p) for p in sys.argv[1:]]
    runs = [r for r in runs if r[0]]
    n = len(runs)
    tot = sum(r[0] for r in runs) / n
    print(f"{'group':16} {'ms/token':>9} {'share':>6} {'of which barrier':>17}   (n={n} runs)")
    for k in ORDER:
        v = sum(r[1][k] for r in runs) / n
        bar = sum(r[2][k] for r in runs) / n
        print(f"{k:16} {v:9.2f} {100*v/tot:5.1f}% {bar:17.2f}")
    print(f"{'graph total':16} {tot:9.2f}")


if __name__ == "__main__":
    main()
