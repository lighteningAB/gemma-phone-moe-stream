#!/usr/bin/env python3
"""Gate 3 token attribution table: python3 bench/attr-summary.py results/gpu-moe-attr-2*   (reads moe_topk / moe_tok lines of patch 0021)"""
import csv, glob, re, sys, os
for d in sorted(sys.argv[1:]):
    if not os.path.exists(d + "/runs.csv"):  # harness stopped after the run (log not UTF-8): raw log only
        rows = [{"run_id": os.path.basename(x).rsplit("-q-", 1)[0], "throttled": "?", "t_gpu_max_max": "?", "t_cpu_max_max": "?", "peak_rss_mb": "?", "exit_code": "?", "abort": "?"} for x in glob.glob(d + "/raw/*")]
    else:
        rows = list(csv.DictReader(open(d + "/runs.csv")))
    for r in rows:
        rid = r["run_id"]
        err = open(glob.glob(f"{d}/raw/{rid}-*/rep1/stderr.txt")[0], errors="replace").read()
        m = re.search(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", err)
        if not m: print(os.path.basename(d), rid, "FAILED", r["exit_code"], r["abort"]); continue
        ms, n = float(m[1]), int(m[2])
        top = re.findall(r"^moe_topk: tok=(\d+) rank=(\d+) id=(\d+) logit=(\S+) piece='(.*)'$", err, re.M)
        ids = [int(x) for x in re.findall(r"^moe_tok: i=\d+ id=(\d+)", err, re.M)]
        met = dict(re.findall(r"^metric:\s*(\w+)=(\S+)", err, re.M))
        print(f"{os.path.basename(d)[-6:]} {rid}: {n} tok, {n/ms*1000:.2f} tok/s ({ms/1000:.2f} s), thr={r['throttled']}, gpuT {r['t_gpu_max_max']}, cpuT {r['t_cpu_max_max']}, rss {r['peak_rss_mb']}, fill_wait {met.get('gpu_fill_wait_ms')}, join {met.get('join_wait_ms')}")
        for l in re.findall(r"^.*ggml_opencl: (?:Adreno class in use|flash_attn path in use|Q4_0 MoE GEMM kernel in use|Adreno generation set).*$", err, re.M): print("   ", l.strip())
        for t in sorted({int(x[0]) for x in top}):
            row = [x for x in top if int(x[0]) == t]
            print(f"    tok {t}: sampled {ids[t] if t < len(ids) else '?'}  margin {float(row[0][3]) - float(row[1][3]):.4f}  " + "  ".join(f"{x[2]} {x[4]!r} {float(x[3]):.4f}" for x in row))
        if len(ids) > 3: print("    ids:", " ".join(map(str, ids)))
