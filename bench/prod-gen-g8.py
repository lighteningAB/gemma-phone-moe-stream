#!/usr/bin/env python3
"""Writes the Gate 8 phone config (heat stop: 2 readings >= 95 C within 1 s, sampler 100 ms; 8080cab, 25a1c2a;
tool a43e63c --hybrid-force-ids): bench/configs/gpu-moe-session-g8.json
  g8-long             default long (no flags): GPU ub 512 at every zone; fast zone trace
  g8-short            default short: CPU route
  g8-cforce-off       h-chat at -n 16, --hybrid-gpu off, ids forced to g7-chat-off's 48 ids (check: = g7-chat-off)
  g8-cforce-stop88    the same with the GPU on, --hybrid-heat-stop 88 --hybrid-pause-ms 30000: stop in chunk 1, KV not empty
  g8-cforce-stop85    the same at 85 C (aim: stop in ub 2, 512 rows kept, the split of the gate 7 divergence)
  g8-cforce-nostop    the same with the default limit and the pause: chunk 1 on the GPU at ub 512, no stop expected
Forced ids: bench/prompts/g8-force-chat.txt (the moe_tok ids of results/gpu-moe-session-g7-20261215-165606).
No temperature override (--hybrid-temp) anywhere. python3 bench/prod-gen-g8.py"""
import copy, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
g7 = json.load(open(os.path.join(ROOT, "bench/configs/gpu-moe-session-g7.json")))
by = {r["id"]: r for r in g7["runs"]}
OUT = "/data/local/tmp/gemma/bench/out"
FORCE = ["--hybrid-force-ids", "/data/local/tmp/gemma/bench/prompts/g8-force-chat.txt"]
PAUSE = ["--hybrid-pause-ms", "30000"]


def mk(new_id, src, drop=(), add=(), note=""):
    r = copy.deepcopy(by[src])
    r["id"], r["_expect"] = new_id, note
    a = r["args"]
    for flag in drop:  # flag + value
        i = a.index(flag)
        del a[i:i + 2]
    a += list(add)
    w = r["wrap"]
    if "zt-" in w[-1]:
        w[-1] = f"{OUT}/zt-{new_id}.tsv"
    else:
        w[-2:] = [f"{OUT}/mem-{new_id}.tsv", f"{OUT}/vm-{new_id}.tsv"]
    return r


runs = [
    mk("g8-long", "g7-long", note="default long: GPU 512 x 6, TTFT ~42 s, 34/34 ids vs g7-off, no stop expected"),
    mk("g8-short", "g7-short", note="default short: CPU short, 64/64 ids = g7-short"),
    mk("g8-cforce-off", "g7-chat-off", add=FORCE, note="forced CPU session: ids and logits = g7-chat-off"),
    mk("g8-cforce-stop88", "g7-chatp-stop88", add=FORCE, note="forced, stop in chunk 1 (KV not empty): per-position logits vs g7-chat-off"),
    mk("g8-cforce-stop85", "g7-chatp-stop88", drop=["--hybrid-heat-stop"], add=["--hybrid-heat-stop", "85"] + FORCE,
       note="forced, earlier stop (aim: 512 GPU rows kept, the gate 7 split)"),
    mk("g8-cforce-nostop", "g7-chatp-stop88", drop=["--hybrid-heat-stop"], add=FORCE, note="forced, chunk 1 on the GPU at ub 512, no stop: the GPU noise band"),
]
cfg = {k: v for k, v in g7.items() if k != "runs"}
cfg.update(name="gpu-moe-session-g8", runs=runs,
           _about="Gate 8 phone runs (bench/prod-gen-g8.py). Binary opencl-prod/llama-moe-session from a43e63c. One id per bench/prod-run.sh call.")
json.dump(cfg, open(os.path.join(ROOT, "bench/configs/gpu-moe-session-g8.json"), "w"), indent=1)
print(len(runs), "runs")

# warm start: the same default long run with the harness cool-down relaxed (shell_max 41 C instead of 38 C), so the
# GPU zone at the start is about 45-50 C (with 38 C the zone at the chunk was 42.2 C in 3 of 3 back-to-back runs).
# Battery <= 38.0 C is still checked before each run (outside bench/run.py).
w = dict(cfg, name="gpu-moe-session-g8w", runs=[mk("g8w-long", "g7-long", note="default long from a warm start")],
         _about="Gate 8 warm-start runs (bench/prod-gen-g8.py): cool-down target shell_max 41 C.")
w["cooldown"] = dict(cfg["cooldown"], target_c=41)
json.dump(w, open(os.path.join(ROOT, "bench/configs/gpu-moe-session-g8w.json"), "w"), indent=1)
