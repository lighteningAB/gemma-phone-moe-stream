#!/usr/bin/env python3
"""Table of the hybrid-session phone runs (bench/prod-run.sh, results/gpu-moe-session-*): one row per run, per chunk
route / reason / tokens / ubatch / GPU zone / times, TTFT from process start, decode, memory minimum, heat.
python3 bench/prod-report.py [SINCE]   (SINCE = results dir timestamp prefix, e.g. 20261215-08)
python3 bench/prod-report.py --ids DIR_A DIR_B   (first token that differs between two runs, with the reference margin)"""
import csv, glob, os, re, statistics as st, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(d):
    rows = list(csv.DictReader(open(os.path.join(d, "runs.csv"))))
    r = rows[-1]
    err = open(glob.glob(os.path.join(d, "raw", "*", "rep1", "stderr.txt"))[0], errors="replace").read()
    out = open(glob.glob(os.path.join(d, "raw", "*", "rep1", "stdout.txt"))[0], errors="replace").read()
    m = dict(re.findall(r"^metric: (\w+)=(\S+)", err, re.M))
    ids = [int(x) for x in re.findall(r"^moe_tok: i=\d+ id=(\d+)", err, re.M)]
    top = {}
    for t, k, i, lg in re.findall(r"^moe_topk: tok=(\d+) rank=(\d) id=(\d+) logit=(\S+)", err, re.M):
        top.setdefault(int(t), []).append((int(i), float(lg)))
    tok = [(int(c), float(x)) for c, x in re.findall(r"^hyb_tok_ms: chunk=(\d+) i=\d+ ms=(\S+)", err, re.M)]
    lines = [l for l in err.splitlines() if l.startswith(("moe-hybrid:", "hybrid: GPU", "error"))]
    return r, m, ids, top, tok, lines, out


def f(x, nd=1):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "-"


def table(since):
    print("| dir | id | rc | batt start C | GPU zone max C | throttled | chunks: route/why/n/ub/zone C | TTFT ms | c0 prompt tok/s incl. hand-off | c0 hand-off ms | model G ms | decode tok/s (c0) | decode rest tok/s | slowest token ms | MemAvail min kB | fallbacks |")
    print("|" + "---|" * 16)
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "gpu-moe-session-2*"))):
        if os.path.basename(d)[len("gpu-moe-session-"):] < since:
            continue
        try:
            r, m, ids, top, tok, lines, out = load(d)
        except (IndexError, FileNotFoundError):
            continue
        ch = []
        for k in range(int(m.get("hyb_n_chunks", 1) or 1)):
            p = f"hyb_c{k}_"
            if p + "route" in m:
                ch.append(f"{m[p+'route']}/{m.get(p+'why','')}/{m.get(p+'n_prompt','')}/{m.get(p+'first_ubatch','')}/{f(m.get(p+'gpu_temp_c'))}")
        slow = max((x for _, x in tok), default=None)
        print(f"| {os.path.basename(d)[-15:]} | {r['run_id']} | {r['exit_code']} | {f(r.get('t_battery_start'))} | {f(r.get('t_gpu_max_max'))} | {r.get('throttled')} | "
              f"{'; '.join(ch) or '-'} | {f(m.get('hyb_ttft_ms', m.get('ttft_ms')), 0)} | {f(m.get('hyb_c0_prompt_incl_handoff_tps'))} | {f(m.get('hyb_c0_handoff_ms'), 0)} | "
              f"{f(m.get('hyb_c0_gpu_load_ms'), 0)} | {f(m.get('hyb_c0_decode_tps', r.get('decode_tps')), 2)} | {f(m.get('hyb_c0_decode_rest_tps'), 2)} | {f(slow, 0)} | "
              f"{m.get('hyb_memavail_min_kb', '-')} | {m.get('hyb_n_fallbacks', '-')} |")


def ids_cmp(a, b):
    _, _, ia, ta, *_ = load(a)
    _, _, ib, tb, *_ = load(b)
    n = min(len(ia), len(ib))
    k = next((i for i in range(n) if ia[i] != ib[i]), None)
    if k is None:
        print(f"{n} of {n} ids equal")
        return
    mg = lambda t: t[k][0][1] - t[k][1][1] if k in t and len(t[k]) > 1 else float("nan")
    print(f"first difference at generated token {k} of {n}: {ia[k]} vs {ib[k]}; top-1/top-2 margin there: {mg(ta):.3f} (A), {mg(tb):.3f} (B)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--ids":
        ids_cmp(sys.argv[2], sys.argv[3])
    else:
        table(sys.argv[1] if len(sys.argv) > 1 else "")
