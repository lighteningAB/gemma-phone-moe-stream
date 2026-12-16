#!/usr/bin/env python3
"""Writes the Gate 7 phone config (heat rule fixes, 89ba00b): bench/configs/gpu-moe-session-g7.json
  g7-long            default long (no flags): ub1 512 then 1024, 95 C limit; fast zone trace
  g7-short           default short: CPU route
  g7-off             long prompt, --hybrid-gpu off: CPU one pass at -ub 512 (same split as a stop after 512 GPU rows)
  g7-stop<C>         long prompt, --hybrid-heat-stop C (lowered limit, crossed in ubatch 2 or later)
  g7-s0              default long with --hybrid-heat-sample-ms 0 (sampler off; boundary readings only)
  g7-chat-stop<C>    h-chat (prose-turn, then chat-doc, then chat-follow) at -n 16, --hybrid-heat-stop C: stop in chunk 1, KV not empty
  g7-chat-off        the same session, --hybrid-gpu off (one pass per chunk at -ub 512)
  g7-chatp-stop<C>, g7-chatp-off   the same with --hybrid-pause-ms 30000 (a936bdd): 30 s before chunks 1 and 2, so the
                     real zone can fall to <= 51 C and chunk 1 can route to the GPU (without it chunk 1 reads 61 C: CPU hot)
Fast zone trace as gate 6 (zt-<id>.tsv, every 0.1 s: /proc/uptime, gpu-0..5 zones, stderr line count).
No temperature override (--hybrid-temp) anywhere. python3 bench/prod-gen-g7.py"""
import copy, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base = json.load(open(os.path.join(ROOT, "bench/configs/gpu-moe-session.json")))
g6 = json.load(open(os.path.join(ROOT, "bench/configs/gpu-moe-session-g6.json")))
by_id = {r["id"]: r for r in base["runs"]}
g6_by = {r["id"]: r for r in g6["runs"]}
OUT = "/data/local/tmp/gemma/bench/out"
WRAP_VM = g6_by["g6-short"]["wrap"][2]
WRAP_ZT = g6_by["g6-stop85"]["wrap"][2]
STOPS = (85, 88, 90)
CHAT_N = 16  # tokens per chunk: a short CPU decode after chunk 0, so the zone at chunk 1 can be <= 51 C (GPU route)


def mk(new_id, src, add=(), note="", zt=True, n=None):
    r = copy.deepcopy(by_id[src])
    r["id"], r["_expect"] = new_id, note
    r["args"] += list(add)
    if n is not None:
        r["args"][r["args"].index("-n") + 1] = str(n)
    if zt:
        r["wrap"] = ["sh", "-c", WRAP_ZT, f"{OUT}/zt-{new_id}.tsv"]
    else:
        r["wrap"] = ["sh", "-c", WRAP_VM, f"{OUT}/mem-{new_id}.tsv", f"{OUT}/vm-{new_id}.tsv"]
    return r


runs = [
    mk("g7-long", "b-long", note="default long: GPU 512 + 1024s, TTFT ~42 s or better, 34/34 ids, heat stop at 95 C or none"),
    mk("g7-short", "b-short", zt=False, note="default short: CPU short, 64/64 ids = g6-short, decode ~11.5 tok/s"),
    mk("g7-off", "b-long", ["--hybrid-gpu", "off"], note="reference: CPU one pass at -ub 512"),
    mk("g7-s0", "b-long", ["--hybrid-heat-sample-ms", "0"], note="sampler off: GPU read rows/s vs g7-long"),
    mk("g7-chat-off", "h-chat", ["--hybrid-gpu", "off"], n=CHAT_N, note="reference session: CPU only, one pass per chunk"),
]
PAUSE = ["--hybrid-pause-ms", "30000"]
runs.append(mk("g7-chatp-off", "h-chat", ["--hybrid-gpu", "off"] + PAUSE, n=CHAT_N, note="reference session with the pause: CPU only"))
for c in STOPS:
    runs.append(mk(f"g7-chatp-stop{c}", "h-chat", ["--hybrid-heat-stop", str(c)] + PAUSE, n=CHAT_N, note=f"pause, then chunk 1 on the GPU, stop at {c} C (KV not empty)"))
for c in STOPS:
    runs.append(mk(f"g7-stop{c}", "b-long", ["--hybrid-heat-stop", str(c)], note=f"stop at {c} C in ubatch 2 or later, GPU rows kept"))
    runs.append(mk(f"g7-chat-stop{c}", "h-chat", ["--hybrid-heat-stop", str(c)], n=CHAT_N, note=f"stop at {c} C in chunk 1 (KV not empty)"))
cfg = {k: v for k, v in g6.items() if k != "runs"}
cfg.update(name="gpu-moe-session-g7", runs=runs,
           _about="Gate 7 phone proof of the heat rule fixes (bench/prod-gen-g7.py). Binary opencl-prod/llama-moe-session from 89ba00b. One id per bench/prod-run.sh call.")
json.dump(cfg, open(os.path.join(ROOT, "bench/configs/gpu-moe-session-g7.json"), "w"), indent=1)
print(len(runs), "runs")
