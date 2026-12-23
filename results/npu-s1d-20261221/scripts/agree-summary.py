import gzip, re, sys, glob
# usage: agree-summary.py  (run from results/npu-s1d-20261221). Reads text/{x2,x4}/*.err.gz
print("kernel prompt | positions | not NPU top | (first 16) | outside top3 | ties | largest gap | positions not top: i (gap, cpu_id->npu_top_id)")
for k in ("x2", "x4"):
    for p in ("check-long", "python", "history"):
        rows = []
        for l in gzip.open(f"text/{k}/{p}.err.gz", "rt"):
            m = re.match(r"chk: i=(\d+) step=(\w+) cpu_id=(\d+) npu_rank=(\d+) npu_ties=(\d+) gap=([\d.]+) npu_top=\[(\d+) ", l)
            if m: rows.append(tuple(map(lambda x: x, m.groups())))
        off = [r for r in rows if r[3] != "0"]
        off16 = [r for r in off if int(r[0]) < 16]
        out3 = [r for r in rows if int(r[3]) >= 3]
        ties = [r for r in rows if r[4] != "0"]
        mg = max(float(r[5]) for r in rows)
        det = ", ".join(f"{r[0]} ({r[5]}, {r[2]}->{r[6]})" for r in off) or "-"
        print(f"{k} {p} | {len(rows)} | {len(off)} | {len(off16)} | {len(out3)} | {len(ties)} | {mg:.3f} | {det}")
