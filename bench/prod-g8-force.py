#!/usr/bin/env python3
"""Gate 8: per-position comparison of teacher-forced runs (llama-moe-session --hybrid-force-ids).
python3 bench/prod-g8-force.py REF_DIR RUN_DIR [RUN_DIR ...]
REF_DIR: the run whose ids were forced (or a forced copy of it). For every generated position of every chunk:
ref top-1 id and margin (top-1 - top-2 logit), the run's top-1 (its argmax under the same forced context), top-1
equal, max |logit diff| over the ids in both top-5 lists, and the diff of the forced (ref) token's logit when it is
in both top-5. Then a summary per chunk: top-1 equal n/n, max shared top-5 diff, and the flips with their ref margin."""
import importlib.util, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("prod_g7", os.path.join(ROOT, "bench", "prod-g7.py"))
g7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g7)


def top(d):
    err = g7.g6.load(d)[4]
    return g7.per_chunk(err)[1]


def main():
    ref, runs = sys.argv[1], sys.argv[2:]
    rt = top(ref)
    for d in runs:
        t = top(d)
        print(f"## {os.path.basename(d)} vs {os.path.basename(ref)}")
        print("chunk\tpos\tref_top1\tref_margin\trun_top1\trun_margin\ttop1_equal\tmax_shared_top5_diff\tref_top1_logit_diff")
        summ = []
        for c in range(min(len(rt), len(t))):
            flips, mx, eq, n = [], 0.0, 0, min(len(rt[c]), len(t[c]))
            for p in range(n):
                a, b = rt[c][p], t[c][p]
                ra, rb = dict(a), dict(b)
                shared = [abs(ra[i] - rb[i]) for i in ra if i in rb]
                md = max(shared) if shared else float("nan")
                mx = max(mx, md)
                e = a[0][0] == b[0][0]
                eq += e
                d1 = rb[a[0][0]] - a[0][1] if a[0][0] in rb else float("nan")
                if not e:
                    flips.append(f"pos {p}: ref {a[0][0]} margin {a[0][1] - a[1][1]:.3f}, run {b[0][0]} margin {b[0][1] - b[1][1]:.3f}")
                print(f"{c}\t{p}\t{a[0][0]}\t{a[0][1] - a[1][1]:.3f}\t{b[0][0]}\t{b[0][1] - b[1][1]:.3f}\t{int(e)}\t{md:.3f}\t{d1:+.3f}")
            summ.append(f"chunk {c}: top-1 equal {eq}/{n}, max shared top-5 diff {mx:.3f}; flips: {'; '.join(flips) or 'none'}")
        for s in summ:
            print("- " + s)


if __name__ == "__main__":
    main()
