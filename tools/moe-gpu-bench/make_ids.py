#!/usr/bin/env python3
"""Cut one layer's prompt routing out of a --moe-trace file for tools/moe-gpu-bench.

usage: make_ids.py TRACE(.gz) LAYER OUT [MAX_ROWS=2048]
       make_ids.py TRACE(.gz) all OUT          every layer, all prompt rows (for the sustained run of moe-gpu-bench)
Output (little-endian): 'MOEIDS01', u32 n_rows, u32 k, u32 n_expert, u32 layer, then per row
i32 ids[k], f32 weights[k] (trace order: descending weight). Rows are the prompt rows of that layer in
position order (ubatches 1.. of the trace; the warm-up ubatch 0 is dropped).
"all" output: 'MOEIDS02', u32 n_layers, u32 n_rows, u32 k, u32 n_expert, then per layer u32 layer, u32 src_layer and the
rows as above. A layer with fewer rows than the others in the trace (the last layer is only computed for the rows
that need logits) takes the rows of the nearest earlier full layer; src_layer says which.
Format of the trace: engine/moe-flash/moe-trace.h. Needs numpy (.venv/bin/python).
"""
import gzip
import struct
import sys

import numpy as np

path, layer, out = sys.argv[1], sys.argv[2], sys.argv[3]
max_rows = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
data = (gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")).read()
magic, version, L, E, k, rec, _ = struct.unpack_from("<8s6I", data, 0)
assert magic == b"MOETRACE" and version == 1
dt = np.dtype([("ubatch", "<u4"), ("row", "<u4"), ("n_rows", "<u4"), ("pos", "<i4"), ("layer", "<u4"),
               ("ids", "<i4", (k,)), ("w", "<f4", (k,))])
assert dt.itemsize == rec
r = np.frombuffer(data, dtype=dt, count=(len(data) - 32) // rec, offset=32)
if layer == "all":
    per = []
    for l in range(L):
        x = r[(r["layer"] == l) & (r["ubatch"] > 0) & (r["n_rows"] > 1)]
        x = x[np.argsort(x["pos"], kind="stable")]
        per.append(x)
    n_rows = max(len(x) for x in per)
    with open(out, "wb") as f:
        f.write(struct.pack("<8s4I", b"MOEIDS02", L, n_rows, k, E))
        for l in range(L):
            src = l
            while len(per[src]) != n_rows:
                src -= 1
            x = per[src]
            assert (np.diff(x["pos"]) == 1).all(), "rows are not consecutive positions"
            f.write(struct.pack("<2I", l, src))
            rows = np.zeros(n_rows, dtype=np.dtype([("ids", "<i4", (k,)), ("w", "<f4", (k,))]))
            rows["ids"], rows["w"] = x["ids"], x["w"]
            f.write(rows.tobytes())
            if src != l:
                print(f"layer {l}: {len(per[l])} rows in the trace, rows of layer {src} used instead")
    for n, kk in ((512, 6), (512, 8), (2048, 6), (2048, 8)):
        cov = [len(np.unique(x["ids"][s:s + n, :kk])) for x in per if len(x) == n_rows for s in range(0, n_rows - n + 1, n)]
        print(f"rows={n} k={kk}: distinct experts per (layer, chunk): mean {np.mean(cov):.1f} min {min(cov)} max {max(cov)} of {E} ({len(cov)} chunks)")
    print(f"wrote {out}: {L} layers x {n_rows} rows, k={k}")
    sys.exit(0)
layer = int(layer)
r = r[(r["layer"] == layer) & (r["ubatch"] > 0) & (r["n_rows"] > 1)]
r = r[np.argsort(r["pos"], kind="stable")][:max_rows]
assert len(r) and (np.diff(r["pos"]) == 1).all(), "rows are not consecutive positions"
with open(out, "wb") as f:
    f.write(struct.pack("<8s4I", b"MOEIDS01", len(r), k, E, layer))
    for x in r:
        f.write(x["ids"].astype("<i4").tobytes() + x["w"].astype("<f4").tobytes())
for n, kk in ((512, 8), (512, 6), (len(r), 8)):
    ids = r["ids"][:n, :kk]
    cnt = np.bincount(ids.ravel(), minlength=E)
    print(f"rows={n} k={kk}: distinct experts {int((cnt > 0).sum())}/{E}, rows per expert max {cnt.max()} "
          f"median {int(np.median(cnt[cnt > 0]))}, tiles of 32 (ceil per expert) {int(np.ceil(cnt / 32).sum())}")
print(f"wrote {out}: {len(r)} rows, k={k}, layer {layer}, positions {r['pos'][0]}..{r['pos'][-1]}")
