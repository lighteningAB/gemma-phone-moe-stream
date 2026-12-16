#!/usr/bin/env python3
"""Writes the Gate 5 phone configs (heat and memory checks of the session fixes, bdc1a7b):
  bench/configs/gpu-moe-session-g5.json      harness cool-down on (regression, reclaim probe, CPU-only reference)
  bench/configs/gpu-moe-session-g5heat.json  harness cool-down OFF (cooldown.enabled=false): back-to-back long prompts
Runs are copies of bench/configs/gpu-moe-session.json ids, with a second on-device reader in the wrap that writes
/proc/meminfo (MemAvailable, MemFree, Cached) and /proc/vmstat reclaim counters every 0.5 s to vm-<id>.tsv
(read-only /proc reads; pulled by bench/prod-run.sh). Run with CONFIG=<json> bench/prod-run.sh <id>.
python3 bench/prod-gen-g5.py"""
import copy, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base = json.load(open(os.path.join(ROOT, "bench/configs/gpu-moe-session.json")))
by_id = {r["id"]: r for r in base["runs"]}
OUT = "/data/local/tmp/gemma/bench/out"
VM_KEYS = "pgscan_kswapd|pgscan_direct|pgsteal_kswapd|pgsteal_direct|pgsteal_file|pgsteal_anon|workingset_refault_file|workingset_refault_anon|pgmajfault|allocstall_normal|allocstall_movable"
# $0 = MemAvailable trace (2 columns, as before), $1 = vmstat trace; then exec the command
WRAP = ("L=$0; V=$1; shift; ( while [ -d /proc/$$ ]; do read u _ < /proc/uptime; s=\"$u\"; "
        "while read k v _; do case $k in MemFree:|MemAvailable:|Cached:) s=\"$s ${k%:}=$v\";; esac; [ \"$k\" = Cached: ] && break; done < /proc/meminfo; "
        "a=${s#*MemAvailable=}; echo \"$u ${a%% *}\" >> \"$L\"; "
        f"while read k v; do case $k in {VM_KEYS}) s=\"$s $k=$v\";; esac; done < /proc/vmstat; "
        "echo \"$s\" >> \"$V\"; sleep 0.5; done ) 2>/dev/null & exec \"$@\"")


def mk(new_id, src, n=None, add=(), note=""):
    r = copy.deepcopy(by_id[src])
    r["id"], r["_expect"] = new_id, note or r.get("_expect", "")
    a = r["args"]
    if n is not None:
        a[a.index("-n") + 1] = str(n)
    a += list(add)
    r["wrap"] = ["sh", "-c", WRAP, f"{OUT}/mem-{new_id}.tsv", f"{OUT}/vm-{new_id}.tsv"]
    return r


runs = [
    # 1. regression of the per-ubatch call split (6b90445): same route, ids, speed as gate 4c
    mk("g5-short", "b-short", note="as gate 4c b-short: CPU short, 64/64 ids = b-short-lc, decode 11.7-12.2 tok/s"),
    mk("g5-long", "b-long", note="as gate 4c b-long: GPU 512 or 1024 by zone, 34/34 ids, TTFT 42.7 (512) / 34.6 s (1024)"),
    # 3. reclaim probe: alternate, 6 each
    mk("g5-rec", "j-short", note="default, no model G (about 4.8 GB free): decode tok/s vs vmstat deltas during decode"),
    mk("g5-rec-g", "j-short-prekeep", note="model G resident (about 2.8 GB free): decode tok/s vs vmstat deltas during decode"),
    # 4. CPU-only path reference for the CPU zone
    mk("g5-short-off", "j-short", add=["--hybrid-gpu", "off"], note="off switch, -n 128: CPU zone max of the CPU-only path"),
]
cfg = {k: v for k, v in base.items() if k != "runs"}
cfg.update(name="gpu-moe-session-g5", runs=runs,
           _about="Gate 5 phone checks (bench/prod-gen-g5.py). Binary opencl-prod/llama-moe-session from bdc1a7b. One id per bench/prod-run.sh call.")
json.dump(cfg, open(os.path.join(ROOT, "bench/configs/gpu-moe-session-g5.json"), "w"), indent=1)
heat = copy.deepcopy(cfg)
heat["cooldown"]["enabled"] = False
heat.update(name="gpu-moe-session-g5heat", runs=[mk("g5-heat", "b-long", note="2. back to back, harness cool-down off: ub, zone at chunk, heat stop line, rows on GPU")],
            _about="Gate 5 back-to-back heat series: cooldown.enabled=false (run.py records the zones, never waits). NOWAIT=1 bench/prod-run.sh; stop after 2 runs over 105 C.")
json.dump(heat, open(os.path.join(ROOT, "bench/configs/gpu-moe-session-g5heat.json"), "w"), indent=1)
print(len(runs), "+ 1 runs")
