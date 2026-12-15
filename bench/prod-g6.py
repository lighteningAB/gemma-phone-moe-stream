#!/usr/bin/env python3
"""Gate 6 table: the GPU heat stop on the phone (configs from bench/prod-gen-g6.py).
python3 bench/prod-g6.py [--ref DIR] DIR [DIR ...]
Per run: route / ubatch, the engine's heat metrics (stop, pred, mid, heat_max_c, heat_samples), the stop log line,
GPU rows done vs CPU tail rows, TTFT, decode tok/s, ids vs --ref (first difference), and, when the fast zone trace
build/prod-phone-logs/zt-<id>-<HHMMSS>.tsv exists (first one that ends after the run dir's start time):
  GPU read window (s from process start; estimated from the metrics: TTFT - ingest time + to-gpu + model G + context),
  zone (max of gpu-0..5) at the GPU read start, the stop time (first trace sample whose stderr line count includes
  the stop line) and the zone then, the max before the stop, and the max after the stop: up to the end of the prompt
  (TTFT) and over the whole run, with its time. Overshoot = max after the stop - the limit."""
import csv, glob, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def trace(rid, dname):
    t = dname[-6:]
    c = sorted(p for p in glob.glob(os.path.join(ROOT, "build/prod-phone-logs", f"zt-{rid}-*.tsv")) if p[-10:-4] > t)
    if not c:
        return None, None
    rows = []
    for line in open(c[0]):
        f = line.split()
        if len(f) == 8:
            rows.append((float(f[0]), max(int(x) for x in f[1:7]) / 1000, int(f[7])))
    return rows, c[0]


def load(d):
    r = list(csv.DictReader(open(os.path.join(d, "runs.csv"))))[-1]
    raw = glob.glob(os.path.join(d, "raw", "*", "rep1"))[0]
    err = open(os.path.join(raw, "stderr.txt"), errors="replace").read()
    m = dict(re.findall(r"^metric: (\w+)=(\S+)", err, re.M))
    meta = dict(kv.split("=") for kv in open(os.path.join(raw, "meta.txt")).read().split())
    ids = [int(x) for x in re.findall(r"^moe_tok: i=\d+ id=(\d+)", err, re.M)]
    rid = os.path.basename(os.path.dirname(raw)).rsplit("-long-research-q", 1)[0].rsplit("-prose-turn", 1)[0]
    return r, m, meta, ids, err, rid


def one(d, ref_ids):
    r, m, meta, ids, err, rid = load(d)
    g = lambda k, dv="-": m.get(k, dv)
    fl = lambda k: float(m.get(k, "nan"))
    lines = err.splitlines()
    stop_i = next((i for i, l in enumerate(lines) if l.startswith("moe-hybrid: GPU zone") and ("C >=" in l or "unreadable" in l)), None)
    stop_line = lines[stop_i][len("moe-hybrid: "):] if stop_i is not None else "none"
    if ref_ids is None:
        idc = "-"
    else:
        n = min(len(ids), len(ref_ids))
        k = next((i for i in range(n) if ids[i] != ref_ids[i]), None)
        idc = f"{n}/{n}" if k is None and len(ids) == len(ref_ids) else (f"{n}/{n} (len {len(ids)} vs {len(ref_ids)})" if k is None else f"diff at {k} of {n}")
    out = {
        "dir": os.path.basename(d)[-15:], "id": rid, "route": f"{g('hyb_c0_route')}/{g('hyb_c0_first_ubatch')}",
        "zone_at_chunk": g("hyb_c0_gpu_temp_c"), "stop/pred/mid": f"{g('hyb_c0_heat_stop')}/{g('hyb_c0_heat_pred')}/{g('hyb_c0_heat_mid')}",
        "heat_max_c": g("hyb_c0_heat_max_c"), "heat_samples": g("hyb_c0_heat_samples"),
        "gpu_rows/cpu_rows": f"{g('hyb_c0_n_first')}/{g('hyb_c0_n_cpu_prompt_tokens')}",
        "gpu_read_ms": g("hyb_c0_prompt_first_ms"), "gpu_rows_per_s": g("hyb_c0_prompt_first_tps"), "tail_ms": g("hyb_c0_tail_ms"),
        "ttft_ms": g("hyb_ttft_ms"), "decode_tps": g("hyb_c0_decode_tps"), "n_gen": g("hyb_c0_n_gen"), "ids": idc,
        "gpu_zone_start/max": f"{r.get('t_gpu_max_start', '-')}/{r.get('t_gpu_max_max', '-')}",
        "cpu_zone_max": r.get("t_cpu_max_max", "-"), "throttled": r.get("throttled", "-"), "stop_line": stop_line,
    }
    tr, path = trace(rid, os.path.basename(d))
    if tr:
        up0 = float(meta["up_start"])
        ttft = fl("hyb_ttft_ms") / 1000
        g0 = ttft - fl("hyb_c0_first_token_ms") / 1000 + (fl("hyb_c0_to_gpu_ms") + fl("hyb_c0_gpu_load_ms") + fl("hyb_c0_gpu_ctx_ms")) / 1000
        g1 = g0 + fl("hyb_c0_prompt_first_ms") / 1000
        at = lambda t: min(tr, key=lambda s: abs(s[0] - up0 - t))[1]
        out["trace"] = f"{os.path.basename(path)} n={len(tr)} dt_med={sorted(b[0] - a[0] for a, b in zip(tr, tr[1:]))[len(tr) // 2]:.2f}s"
        out["gpu_read_s"] = f"{g0:.1f}-{g1:.1f}" if g0 == g0 else "-"
        out["zone_at_gpu_start"] = f"{at(g0):.1f}" if g0 == g0 else "-"
        if stop_i is not None:
            ts = next((s[0] - up0 for s in tr if s[2] >= stop_i + 1), None)
            if ts is not None:
                before = [s[1] for s in tr if s[0] - up0 <= ts]
                after_p = [(s[1], s[0] - up0) for s in tr if ts < s[0] - up0 <= ttft]
                after_all = [(s[1], s[0] - up0) for s in tr if s[0] - up0 > ts]
                out["stop_at_s"] = f"{ts:.2f} (log line seen; GPU read started {g0:.1f})"
                out["zone_at_stop"] = f"{at(ts):.1f}"
                out["max_before_stop"] = f"{max(before):.1f}"
                if after_p:
                    mx = max(after_p)
                    out["max_after_stop_to_ttft"] = f"{mx[0]:.1f} at {mx[1]:.1f} s"
                if after_all:
                    mx = max(after_all)
                    out["max_after_stop_all"] = f"{mx[0]:.1f} at {mx[1]:.1f} s"
                lm = re.search(r">= ([\d.]+) C", stop_line)
                ab = re.search(r"^(\d+)\.(\d+)\.(\d+)\.\d+ E process_ubatch", err, re.M)  # llama log clock (m.ss.ms) at the abort
                if ab:
                    out["abort_at_s (llama clock)"] = f"{int(ab.group(1)) * 60 + int(ab.group(2)) + int(ab.group(3)) / 1000:.2f}"
                if lm:
                    lim = float(lm.group(1))
                    cross = next((s[0] - up0 for s in tr if g0 <= s[0] - up0 and s[1] >= lim), None)
                    if cross is not None:
                        pk = max((s[1], s[0] - up0) for s in tr if cross <= s[0] - up0 <= ts + 1)
                        out["trace_first_ge_limit_s"] = f"{cross:.2f} (stop seen {ts - cross:.2f} s later)"
                        out["peak_from_crossing_to_stop+1s"] = f"{pk[0]:.1f} at {pk[1]:.2f} s (limit + {pk[0] - lim:.1f})"
                first5 = [s[1] for s in tr if ts < s[0] - up0 <= ts + 5]
                out["max_in_5s_after_stop"] = f"{max(first5):.1f}" if first5 else "-"
        else:
            win = [(s[1], s[0] - up0) for s in tr if g0 <= s[0] - up0 <= g1]
            if win:
                mx = max(win)
                out["max_in_gpu_read"] = f"{mx[0]:.1f} at {mx[1]:.1f} s"
            mx = max((s[1], s[0] - up0) for s in tr)
            out["max_all"] = f"{mx[0]:.1f} at {mx[1]:.1f} s"
            out["n_trace_ge_100"] = sum(s[1] >= 100 for s in tr if g0 <= s[0] - up0 <= g1)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    ref = None
    if a and a[0] == "--ref":
        ref = load(a[1])[3]
        a = a[2:]
    for d in a:
        print("## " + os.path.basename(d))
        for k, v in one(d, ref).items():
            print(f"- {k}: {v}")
