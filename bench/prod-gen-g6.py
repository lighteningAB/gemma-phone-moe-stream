#!/usr/bin/env python3
"""Writes the Gate 6 phone config (heat stop redesign, fd4031a): bench/configs/gpu-moe-session-g6.json
  g6-short, g6-long   regression of the default path; same wrap as gate 5 (MemAvailable + vmstat every 0.5 s)
  g6-stop85           long prompt, --hybrid-ub 1024, --hybrid-heat-stop 85 (a lowered limit that gate 4c/5 runs pass)
  g6-stop100          long prompt, --hybrid-ub 1024, default limit (100 C)
  g6-off              long prompt, --hybrid-gpu off: CPU one pass at -ub 512 (the split of a CPU tail after a stop)
The g6-stop* wrap writes a fast zone trace (zt-<id>.tsv, every 0.1 s): /proc/uptime, the 6 gpu-* zones (m C),
and the line count of stderr.txt (maps a log line to a time). Read-only reads; pulled by bench/prod-run.sh.
No temperature override (--hybrid-temp) anywhere. python3 bench/prod-gen-g6.py"""
import copy, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base = json.load(open(os.path.join(ROOT, "bench/configs/gpu-moe-session.json")))
g5 = json.load(open(os.path.join(ROOT, "bench/configs/gpu-moe-session-g5.json")))
by_id = {r["id"]: r for r in base["runs"]}
OUT = "/data/local/tmp/gemma/bench/out"
WRAP_VM = g5["runs"][0]["wrap"][2]
ZONES = " ".join(f"/sys/class/thermal/thermal_zone{z}/temp" for z in range(37, 43))  # gpu-0..gpu-5 on this phone
WRAP_ZT = ("L=$0; ( while [ -d /proc/$$ ]; do read u _ < /proc/uptime; s=\"$u\"; "
           f"for p in {ZONES}; do read t < $p; s=\"$s $t\"; done; "
           f"n=$(wc -l < {OUT}/current/stderr.txt); echo \"$s $n\" >> \"$L\"; sleep 0.1; done ) 2>/dev/null & exec \"$@\"")


def mk(new_id, src, add=(), note="", zt=False):
    r = copy.deepcopy(by_id[src])
    r["id"], r["_expect"] = new_id, note
    r["args"] += list(add)
    if zt:
        r["wrap"] = ["sh", "-c", WRAP_ZT, f"{OUT}/zt-{new_id}.tsv"]
    else:
        r["wrap"] = ["sh", "-c", WRAP_VM, f"{OUT}/mem-{new_id}.tsv", f"{OUT}/vm-{new_id}.tsv"]
    return r


runs = [
    mk("g6-short", "b-short", note="regression: CPU short, 64/64 ids = gate 5 g5-short, decode 11.5-12.2 tok/s, TTFT 5.0-5.1 s"),
    mk("g6-long", "b-long", note="regression: GPU 1024 (zone <= 43 C) or 512, 34/34 ids, TTFT 34.7 (1024) / 42.3-42.5 s (512); GPU read rows/s vs gate 5"),
    mk("g6-stop85", "b-long", ["--hybrid-ub", "1024", "--hybrid-heat-stop", "85"], zt=True,
       note="stop fires: a 'GPU zone ... >= 85.0 C' or predictive line; GPU rows done vs CPU tail; overshoot after the stop"),
    mk("g6-stop100", "b-long", ["--hybrid-ub", "1024"], zt=True,
       note="default 100 C limit at forced 1024: does it fire naturally (gate 4c/5: 97-102.6 C peaks)"),
    mk("g6-off", "b-long", ["--hybrid-gpu", "off"], zt=True, note="ids reference: CPU one pass at -ub 512 (the tail split after a stop at a multiple of 1024)"),
]
cfg = {k: v for k, v in base.items() if k != "runs"}
cfg.update(name="gpu-moe-session-g6", runs=runs,
           _about="Gate 6 phone proof of the heat stop (bench/prod-gen-g6.py). Binary opencl-prod/llama-moe-session from fd4031a. One id per bench/prod-run.sh call.")
json.dump(cfg, open(os.path.join(ROOT, "bench/configs/gpu-moe-session-g6.json"), "w"), indent=1)
print(len(runs), "runs")
