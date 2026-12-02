#!/usr/bin/env python3
"""Read a --moe-trace file (format: engine/moe-flash/moe-trace.h).

  read_trace.py TRACE                 summary, popularity of --layer, adjacent overlap
  read_trace.py TRACE --csv OUT.csv   also dump one row per record

Phase: a record is "prompt" if its ubatch has more than one row, else "gen".
The common warmup decode is ubatch 0; it is dropped automatically when a later
ubatch starts again at position 0 (the warmup clears the KV cache).
Stdlib only.
"""
import argparse
import csv
import struct
import sys
from collections import Counter, defaultdict

HEADER = struct.Struct("<8s6I")
RECORD_HEAD = struct.Struct("<3IiI")  # ubatch, row, n_rows, pos, layer
MAGIC = b"MOETRACE"


def load(path):
    with open(path, "rb") as f:
        data = f.read()
    magic, version, n_layer, n_expert, k, rec_size, _ = HEADER.unpack_from(data, 0)
    if magic != MAGIC or version != 1:
        sys.exit(f"{path}: not a v1 moe trace")
    assert rec_size == RECORD_HEAD.size + 8 * k
    body = memoryview(data)[HEADER.size:]
    n = len(body) // rec_size
    if len(body) % rec_size:
        print(f"warning: {len(body) % rec_size} trailing bytes ignored (truncated trace)", file=sys.stderr)
    ids_fmt = struct.Struct(f"<{k}i{k}f")
    recs = []
    for i in range(n):
        off = i * rec_size
        ubatch, row, n_rows, pos, layer = RECORD_HEAD.unpack_from(body, off)
        vals = ids_fmt.unpack_from(body, off + RECORD_HEAD.size)
        ids = tuple(e for e in vals[:k] if e >= 0)
        recs.append((ubatch, row, n_rows, pos, layer, ids, vals[k:k + len(ids)]))
    return dict(n_layer=n_layer, n_expert=n_expert, k=k), recs


def drop_warmup(recs):
    if not recs or recs[0][0] != 0:
        return recs, False
    restarts = any(r[0] > 0 and r[3] == 0 for r in recs)
    return ([r for r in recs if r[0] != 0], True) if restarts else (recs, False)


def phase(r):
    return "prompt" if r[2] > 1 else "gen"


def overlap_by_layer(recs, k, which):
    """Mean |E_t & E_{t-1}| / k between tokens at consecutive positions, per layer and phase.
    The last layer usually only sees output rows during the prompt, which have no neighbours."""
    seqs = defaultdict(list)  # layer -> [(ubatch, row, ids)]
    for r in recs:
        if phase(r) == which:
            seqs[r[4]].append((r[0], r[1], set(r[5]), r[3]))
    out = {}
    for layer, toks in seqs.items():
        toks.sort(key=lambda t: (t[0], t[1]))
        pairs = [len(a[2] & b[2]) / k for a, b in zip(toks, toks[1:]) if b[3] == a[3] + 1]
        if pairs:
            out[layer] = sum(pairs) / len(pairs)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--layer", type=int, help="layer for the popularity histogram (default: first MoE layer)")
    ap.add_argument("--phase", choices=["all", "prompt", "gen"], default="all", help="records used for the histogram")
    ap.add_argument("--top", type=int, default=20, help="experts shown in the histogram")
    ap.add_argument("--keep-warmup", action="store_true")
    ap.add_argument("--csv", help="write one row per record to this file")
    a = ap.parse_args()

    hdr, recs = load(a.trace)
    k = hdr["k"]
    if not a.keep_warmup:
        recs, dropped = drop_warmup(recs)
        if dropped:
            print("dropped warmup ubatch 0")

    n_prompt = sum(1 for r in recs if phase(r) == "prompt")
    print(f"n_layer={hdr['n_layer']} n_expert={hdr['n_expert']} n_expert_used={k}")
    print(f"records={len(recs)} (prompt {n_prompt}, gen {len(recs) - n_prompt}) "
          f"ubatches={len({r[0] for r in recs})}")

    per_layer = Counter(r[4] for r in recs)
    layers = sorted(per_layer)
    print("records per layer:", " ".join(f"{l}:{per_layer[l]}" for l in layers))

    wsum = [sum(r[6]) for r in recs]
    if wsum:
        print(f"router weight sum per record: min {min(wsum):.4f} mean {sum(wsum) / len(wsum):.4f} max {max(wsum):.4f}")

    if layers:
        layer = a.layer if a.layer is not None else layers[0]
        sel = [r for r in recs if r[4] == layer and (a.phase == "all" or phase(r) == a.phase)]
        pop = Counter(e for r in sel for e in r[5])
        total = sum(pop.values()) or 1
        print(f"\nexpert popularity, layer {layer}, phase {a.phase}, {len(sel)} tokens, "
              f"{len(pop)}/{hdr['n_expert']} experts used")
        for e, c in pop.most_common(a.top):
            print(f"  {e:4d} {c:6d} {100 * c / total:5.1f}% {'#' * round(60 * c / pop.most_common(1)[0][1])}")

    for which in ("gen", "prompt"):
        ov = overlap_by_layer(recs, k, which)
        if ov:
            mean = sum(ov.values()) / len(ov)
            print(f"\nadjacent-token overlap ({which}): mean {mean:.3f} (fraction of the {k} experts also used by the previous position); per layer:")
            print("  " + " ".join(f"{l}:{ov[l]:.2f}" for l in sorted(ov)))

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ubatch", "row", "n_rows", "pos", "layer", "phase"]
                       + [f"id{j}" for j in range(k)] + [f"w{j}" for j in range(k)])
            for r in recs:
                ids, ws = list(r[5]), list(r[6])
                w.writerow(list(r[:5]) + [phase(r)] + ids + [""] * (k - len(ids))
                           + [f"{x:.6g}" for x in ws] + [""] * (k - len(ws)))
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()
