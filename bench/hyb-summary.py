#!/usr/bin/env python3
"""Table of the hybrid runs: python3 bench/hyb-summary.py results/gpu-moe-hybrid-2*   (reads results/gpu-moe-hybrid-starts.tsv for battery / MemAvailable)"""
import csv, glob, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
starts = {}
for line in open(os.path.join(ROOT, "results/gpu-moe-hybrid-starts.tsv")):
    f = line.rstrip("\n").split("\t")
    kv = dict(x.split("=", 1) for x in f[2:] if "=" in x)
    if "dir" in kv:
        starts[os.path.basename(kv["dir"])] = {**pend, **kv}
    else:
        pend = kv
print("| dir | id | battery start C | thr | load s | prompt tok/s (first phase / + rest / + hand-off) | hand-off s (get, free, CPU ready, set) | TTFT s | decode tok/s (runs) | peak RSS MiB | MemAvailable min GB (wrapper; tool: prompt / CPU ready / decode) | GPU zone max C |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for d in sys.argv[1:]:
    r = list(csv.DictReader(open(os.path.join(d, "runs.csv"))))[-1]
    e = open(glob.glob(f"{d}/raw/*/rep1/stderr.txt")[0], errors="replace").read()
    m = {k: v for k, v in re.findall(r"^metric:\s*(\w+)=(\S+)", e, re.M)}
    s = starts.get(os.path.basename(d), {})
    g = lambda k, sc=1.0, nd=1: f"{float(m[k]) * sc:.{nd}f}" if k in m else "-"
    pe = re.search(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second", e)
    ev = re.search(r"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) runs.*?([\d.]+) tokens per second", e)
    ld = re.search(r"load time =\s*([\d.]+) ms", e)
    hyb = "hyb_mode" in m and m["hyb_mode"] != "off"
    if "hyb_mode" in m:
        prompt = f"{g('hyb_prompt_first_tps', 1, 2)} / {g('hyb_prompt_tps', 1, 2)} / {g('hyb_prompt_incl_handoff_tps', 1, 2)}" if hyb else f"{g('hyb_prompt_tps', 1, 2)}"
        hand = f"{g('hyb_handoff_ms', 1e-3, 2)} ({g('hyb_state_get_ms', 1e-3, 2)}, {g('hyb_free_ms', 1e-3, 2)}, {g('hyb_cpu_ready_ms', 1e-3, 2)}, {g('hyb_state_set_ms', 1e-3, 2)})" if hyb else "-"
        ttft = g("hyb_ttft_ms", 1e-3, 1)
        mem = f"{g('hyb_memavail_min_prompt_kb', 1e-6, 2)} / {g('hyb_memavail_min_cpu_ready_kb', 1e-6, 2)} / {g('hyb_memavail_min_decode_kb', 1e-6, 2)}"
    else:
        prompt, hand, mem = (pe[3] if pe else "-"), "-", "-"
        # llama-completion: load + prompt (process start to the load timer start is not in it)
        ttft = f"{(float(ld[1]) + float(pe[1])) / 1000:.1f} (load + prompt)" if ld and pe else "-"
    mm = float(s.get("memavail_min_kb", "nan")) / 1e6
    print(f"| `{os.path.basename(d)[-6:]}` | `{r['run_id']}` | {float(s.get('batt_start', 'nan')) / 10:.1f} | {r['throttled']} | {float(ld[1]) / 1000:.1f} | {prompt} | {hand} | {ttft} | "
          f"{ev[3] if ev else '-'} ({ev[2] if ev else '-'}) | {float(r['peak_rss_mb']):.0f} | {mm:.2f}; {mem} | {r['t_gpu_max_max']} |")
