#!/usr/bin/env python3
"""Gate 7 table: the heat rule fixes on the phone (configs from bench/prod-gen-g7.py).
python3 bench/prod-g7.py [--ref DIR] DIR [DIR ...]
Per run: the gate 6 fields of chunk 0 (bench/prod-g6.py: route, heat metrics, stop line, rows, TTFT, decode, fast zone
trace: max in the GPU read, stop time, overshoot), then per chunk k: route / why / zone at the decision / ubatch,
GPU rows / CPU rows, heat stop / mid, heat_max_c, GPU read rows/s, ingest ms, decode tok/s, and against --ref the
sampled ids (first difference) and the top-5 ids and logits (max |logit diff| over the tokens whose top-5 ids are equal)."""
import glob, importlib.util, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("prod_g6", os.path.join(ROOT, "bench", "prod-g6.py"))
g6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g6)


def per_chunk(err):
    """sampled ids and top-5 (id, logit) per chunk; i / tok count over the whole run, so a chunk starts at its
    'moe-hybrid: chunk' log line (printed after the chunk's prompt is read, before its first token)"""
    ids, top = [], []
    for l in err.splitlines():
        if l.startswith("moe-hybrid: chunk "):
            ids.append([])
            top.append([])
            continue
        m = re.match(r"moe_tok: i=(\d+) id=(\d+)", l)
        if m:
            ids[-1].append(int(m.group(2)))
            continue
        m = re.match(r"moe_topk: tok=(\d+) rank=(\d+) id=(\d+) logit=(\S+)", l)
        if m:
            r = int(m.group(2))
            if r == 0:
                top[-1].append([])
            top[-1][-1].append((int(m.group(3)), float(m.group(4))))
    return ids, top


def cmp(a_ids, a_top, b_ids, b_top):
    n = min(len(a_ids), len(b_ids))
    k = next((i for i in range(n) if a_ids[i] != b_ids[i]), None)
    s = f"{n}/{n}" if k is None and len(a_ids) == len(b_ids) else (f"{n}/{n} (len {len(a_ids)} vs {len(b_ids)})" if k is None else f"diff at {k} of {n}")
    nt = min(len(a_top), len(b_top))
    same = [i for i in range(nt) if [x[0] for x in a_top[i]] == [x[0] for x in b_top[i]]]
    md = max((abs(x[1] - y[1]) for i in same for x, y in zip(a_top[i], b_top[i])), default=float("nan"))
    sets = sum(sorted(x[0] for x in a_top[i]) == sorted(x[0] for x in b_top[i]) for i in range(nt))
    d1 = max((abs(a_top[i][0][1] - b_top[i][0][1]) for i in range(nt) if a_top[i][0][0] == b_top[i][0][0]), default=float("nan"))
    return (f"ids {s}; top-5 ids equal in order {len(same)}/{nt}, as a set {sets}/{nt}; max logit diff {md:.4f} (tokens with equal top-5); "
            f"max top-1 logit diff {d1:.4f}")


def chunks(d, ref):
    r, m, meta, ids, err, rid = g6.load(d)
    ci, ct = per_chunk(err)
    rr = None
    if ref:
        rerr = g6.load(ref)[4]
        rr = per_chunk(rerr)
    out = []
    k = 0
    while f"hyb_c{k}_route" in m:
        g = lambda x: m.get(f"hyb_c{k}_{x}", "-")
        s = (f"c{k}: {g('route')}/{g('why')} zone {g('gpu_temp_c')} ub {g('first_ubatch')}; rows gpu/cpu {g('n_first')}/{g('n_cpu_prompt_tokens')}; "
             f"stop/mid {g('heat_stop')}/{g('heat_mid')} heat_max {g('heat_max_c')} ({g('heat_samples')} readings); "
             f"GPU read {g('prompt_first_ms')} ms = {g('prompt_first_tps')} rows/s; ingest {g('ingest_ms')} ms; decode {g('decode_tps')} tok/s, n_gen {g('n_gen')}")
        if rr and k < len(ci) and k < len(rr[0]):
            s += "; vs ref: " + cmp(ci[k], ct[k] if k < len(ct) else [], rr[0][k], rr[1][k] if k < len(rr[1]) else [])
        out.append(s)
        k += 1
    stops = [l[len("moe-hybrid: "):] for l in err.splitlines() if l.startswith("moe-hybrid: GPU zone") or l.startswith("moe-hybrid: chunk")]
    return out, stops


if __name__ == "__main__":
    a = sys.argv[1:]
    ref = None
    if a and a[0] == "--ref":
        ref, a = a[1], a[2:]
    ref_ids = g6.load(ref)[3] if ref else None
    for d in a:
        print("## " + os.path.basename(d))
        for k, v in g6.one(d, ref_ids).items():
            print(f"- {k}: {v}")
        cs, stops = chunks(d, ref)
        for c in cs:
            print(f"- {c}")
        for l in stops:
            print(f"- log: {l}")
