#!/usr/bin/env python3
"""Writes the Gate 10 CLI config: llama-moe-session at the service defaults (plain GGUF, k 8 = the model's own
expert count, no --override-kv), default long prompt (the g8-long run otherwise unchanged): bench/configs/gpu-moe-session-g10.json
  g10-k8-long      GPU route by the policy (defaults)
  g10-k8-long-off  the same with --hybrid-gpu off (CPU reference)
Same binary as gate 8 (opencl-prod/llama-moe-session, c87d949d). No temperature override. python3 bench/prod-gen-g10.py"""
import copy, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
g8 = json.load(open(os.path.join(ROOT, "bench/configs/gpu-moe-session-g8.json")))
src = next(r for r in g8["runs"] if r["id"] == "g8-long")
OUT = "/data/local/tmp/gemma/bench/out"
PLAIN = "/data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.gguf"


def mk(new_id, add=(), note=""):
    r = copy.deepcopy(src)
    r["id"], r["_expect"] = new_id, note
    a = r["args"]
    a[a.index("-m") + 1] = PLAIN
    i = a.index("--override-kv")
    del a[i:i + 2]
    a += list(add)
    r["wrap"][-1] = f"{OUT}/zt-{new_id}.tsv"
    return r


runs = [mk("g10-k8-long", note="k 8 plain, defaults: GPU ub 512, TTFT ~40-46 s"),
        mk("g10-k8-long-off", add=["--hybrid-gpu", "off"], note="k 8 plain, CPU: TTFT ~100 s")]
cfg = {k: v for k, v in g8.items() if k != "runs"}
cfg.update(name="gpu-moe-session-g10", runs=runs,
           _about="Gate 10 CLI speed at the service defaults (bench/prod-gen-g10.py). One id per bench/prod-run.sh call.")
json.dump(cfg, open(os.path.join(ROOT, "bench/configs/gpu-moe-session-g10.json"), "w"), indent=1)
print(len(runs), "runs")
