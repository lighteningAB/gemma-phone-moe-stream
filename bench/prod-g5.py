#!/usr/bin/env python3
"""Gate 5 table: heat, route and memory/reclaim per run (configs from bench/prod-gen-g5.py).
python3 bench/prod-g5.py DIR [DIR ...]
Per run: route / ubatch / GPU zone at the chunk, GPU and CPU zone at start and max, heat stop (log line), GPU rows,
TTFT, decode tok/s, MemAvailable min. When build/prod-phone-logs/vm-<id>-<HHMMSS>.tsv exists (pulled by prod-run.sh,
the first one that ends after the run dir's start time): /proc/vmstat deltas over the decode window
(first to last hyb_tok_ms at=, samples inside it, mapped onto /proc/uptime with the trace's first sample = main()), MemAvailable and
MemFree range in that window. Deltas are in pages (4 KiB)."""
import csv, glob, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ["pgscan_kswapd", "pgscan_direct", "pgsteal_kswapd", "pgsteal_direct", "workingset_refault_file", "workingset_refault_anon", "pgmajfault"]


def vm_trace(rid, dname):
    t = dname[-6:]
    c = sorted(p for p in glob.glob(os.path.join(ROOT, "build/prod-phone-logs", f"vm-{rid}-*.tsv")) if p[-10:-4] > t)
    if not c:
        return None
    rows = []
    for line in open(c[0]):
        f = line.split()
        if len(f) > 3:
            rows.append((float(f[0]), {k: int(v) for k, v in (x.split("=") for x in f[1:])}))
    return rows


def one(d):
    r = list(csv.DictReader(open(os.path.join(d, "runs.csv"))))[-1]
    err = open(glob.glob(os.path.join(d, "raw", "*", "rep1", "stderr.txt"))[0], errors="replace").read()
    m = dict(re.findall(r"^metric: (\w+)=(\S+)", err, re.M))
    stop = re.findall(r"GPU zone ([\d.]+) C >= [\d.]+ C after (\d+) of (\d+) GPU rows", err)
    c0 = float(m.get("hyb_clock0_ms", "nan"))
    at = [float(a) - c0 for c, a in re.findall(r"^hyb_tok_ms: chunk=(\d+) i=\d+ ms=\S+ at=(\S+)", err, re.M) if c == "0"]
    o = {"dir": os.path.basename(d)[-15:], "id": r["run_id"], "rc": r["exit_code"], "abort": r.get("abort"),
         "route": f"{m.get('hyb_c0_route')}/{m.get('hyb_c0_why')}", "ub": m.get("hyb_c0_first_ubatch"),
         "zone_chunk": m.get("hyb_c0_gpu_temp_c"), "gpu_rows": m.get("hyb_c0_n_first"), "n_prompt": m.get("hyb_c0_n_prompt"),
         "heat_stop": m.get("hyb_c0_heat_stop"), "stop_line": "; ".join(f"{z} C after {a}/{b}" for z, a, b in stop) or "-",
         "gpu_start": r.get("t_gpu_max_start"), "gpu_max": r.get("t_gpu_max_max"), "cpu_start": r.get("t_cpu_max_start"),
         "cpu_max": r.get("t_cpu_max_max"), "batt_start": r.get("t_battery_start"), "throttled": r.get("throttled"),
         "cooldown_s": r.get("cooldown_wait_s"), "cooldown": r.get("cooldown_reached"),
         "ttft_s": f"{float(m.get('hyb_ttft_ms', 'nan')) / 1000:.2f}", "decode_tps": m.get("hyb_c0_decode_tps", r.get("decode_tps")),
         "n_gen": len(at) + 1 if at else 0, "memavail_min_kb": m.get("hyb_memavail_min_kb"), "fallbacks": m.get("hyb_n_fallbacks")}
    vm = vm_trace(r["run_id"], os.path.basename(d))
    if vm and at:
        u0 = vm[0][0]
        a, b = u0 + at[0] / 1000, u0 + at[-1] / 1000
        s0 = max((x for x in vm if x[0] <= a), key=lambda x: x[0], default=vm[0])
        # last sample inside the window (the first one after it can be after the process exit: memory back)
        s1 = max((x for x in vm if x[0] <= b), key=lambda x: x[0], default=vm[-1])
        win = [x for x in vm if s0[0] <= x[0] <= s1[0]]
        o["dec_s"] = f"{s1[0] - s0[0]:.1f}"
        for k in KEYS:
            o["d_" + k] = s1[1].get(k, 0) - s0[1].get(k, 0)
        o["ma_win_kb"] = f"{min(x[1]['MemAvailable'] for x in win)}-{max(x[1]['MemAvailable'] for x in win)}"
        o["mf_win_min_kb"] = min(x[1]["MemFree"] for x in win)
        # whole run (main() to the last sample)
        for k in ("pgscan_kswapd", "pgscan_direct", "workingset_refault_file"):
            o["run_" + k] = vm[-1][1].get(k, 0) - vm[0][1].get(k, 0)
    return o


if __name__ == "__main__":
    rows = []
    for d in sys.argv[1:]:
        try:
            rows.append(one(d))
        except (IndexError, FileNotFoundError, ValueError) as e:
            print(f"{d}: error {e}", file=sys.stderr)
    keys = []
    for o in rows:
        keys += [k for k in o if k not in keys]
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for o in rows:
        print("| " + " | ".join(str(o.get(k, "")) for k in keys) + " |")
