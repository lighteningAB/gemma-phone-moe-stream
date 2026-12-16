#!/usr/bin/env python3
"""Summary of the OpenCL backend's cl_trace.json + cl_profiling.csv (GGML_OPENCL_PROFILING build).

    python3 bench/g-trace.py <dir with cl_trace.json and cl_profiling.csv> [gap_ms]

Prints: kernel count, sum of device execution time (end - start), device busy time as a union of the
intervals, the same per burst group (a new group starts after a device idle gap > gap_ms, default 1000),
and the execution time per ggml op and per kernel. Timestamps are the device's (CL_PROFILING_COMMAND_*).
"""
import csv, json, re, sys, collections
d = sys.argv[1]; gap_ms = float(sys.argv[2]) if len(sys.argv) > 2 else 1000.0
ev = []   # (start_us, end_us, queued_us, name)
cur = {}
pat = re.compile(r'"name": "([^"]*)".*"ph": "(.)", "ts": (\d+),.*"tid": "(\w+)"')
host = None
with open(d + "/cl_trace.json") as f:
    for line in f:
        m = pat.search(line)
        if not m: continue
        name, ph, ts, tid = m[1], m[2], int(m[3]), m[4]
        if tid == "Host":
            if ph == "B": host = ts
        else:
            if ph == "B": cur = {"s": ts, "q": host, "n": name}
            else: ev.append((cur["s"], ts, cur["q"], cur["n"]))
ev.sort()
n = len(ev); tot = sum(e - s for s, e, _, _ in ev)
print(f"kernels {n}  exec sum {tot/1e3:.1f} ms  span {(ev[-1][1]-ev[0][0])/1e6:.2f} s")
# union + groups split at idle gaps
groups = []; g = None; last_end = None
for s, e, q, name in ev:
    if last_end is None or s - last_end > gap_ms * 1e3:
        g = {"t0": s, "t1": e, "busy": 0, "n": 0, "exec": 0}; groups.append(g); busy_end = s
    else:
        busy_end = last_end
    g["busy"] += max(0, e - max(s, busy_end)); g["exec"] += e - s; g["n"] += 1; g["t1"] = max(g["t1"], e)
    last_end = max(e, last_end or e)
print(f"groups (idle gap > {gap_ms:.0f} ms): {len(groups)}")
for i, g in enumerate(groups):
    print(f"  group {i}: t0 {(g['t0']-ev[0][0])/1e6:8.2f} s  span {(g['t1']-g['t0'])/1e6:7.2f} s  kernels {g['n']:6d}  exec {g['exec']/1e3:9.1f} ms  busy(union) {g['busy']/1e3:9.1f} ms")
# idle gap histogram (device idle between consecutive kernels)
gaps = []; le = None
for s, e, q, name in ev:
    if le is not None and s > le: gaps.append(s - le)
    le = max(e, le or e)
for lo, hi in ((0, 0.1), (0.1, 1), (1, 10), (10, 100), (100, 1000), (1000, 1e9)):
    sel = [x for x in gaps if lo * 1e3 <= x < hi * 1e3]
    print(f"  idle gaps {lo:g}-{hi:g} ms: n {len(sel):6d}  sum {sum(sel)/1e3:9.1f} ms")
# queued -> start latency
lat = sorted(s - q for s, e, q, name in ev if q is not None)
if lat: print(f"queued->start: median {lat[len(lat)//2]/1e3:.2f} ms  p90 {lat[int(len(lat)*.9)]/1e3:.2f} ms  max {lat[-1]/1e3:.1f} ms")
byk = collections.Counter(); cnt = collections.Counter()
for s, e, q, name in ev: byk[name] += e - s; cnt[name] += 1
print("per kernel (ms, count):")
for k, v in byk.most_common(25): print(f"  {v/1e3:10.1f}  {cnt[k]:6d}  {k}")
byop = collections.Counter(); cop = collections.Counter()
with open(d + "/cl_profiling.csv") as f:
    r = csv.reader(f); next(r)
    for row in r:
        byop[row[0]] += float(row[2]); cop[row[0]] += 1
print("per ggml op (ms, count):")
for k, v in byop.most_common(20): print(f"  {v:10.1f}  {cop[k]:6d}  {k}")
