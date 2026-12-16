#!/usr/bin/env python3
"""Writes bench/configs/gpu-moe-hybrid.json: hybrid (GPU prefill, CPU decode, one process) against the pure CPU run.
python3 bench/hyb-gen.py"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = "/data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.prepacked-4x8.gguf"
X = "/data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.experts-adreno-trans4ns.bin"
# the best CPU decode configuration: 4 GB pool, k = 6, head screen, hits first, lookahead 4 with the Q8_0 router
CPU_ENV = {"MOE_FLASH_HEAD_SCREEN": "1024", "MOE_FLASH_LOOKAHEAD": "4", "MOE_FLASH_HITS_FIRST": "1", "MOE_FLASH_LOOKAHEAD_Q8": "1"}
WRAP = "L=$0; ( while [ -d /proc/$$ ]; do read u _ < /proc/uptime; while read k v _; do [ \"$k\" = MemAvailable: ] && break; done < /proc/meminfo; echo \"$u $v\"; sleep 0.5; done ) > \"$L\" 2>/dev/null & exec \"$@\""

def run(rid, prompt, n, binary="llama-completion", extra=(), env=None, topk=64, ub=512):
    e = dict(CPU_ENV); e.update(env or {}); e["MOE_LOG_TOPK"] = str(topk)
    return {"id": rid, "variant": "opencl-hyb", "binary": binary, "parser": "llama-cli", "threads": 6, "prompts": [prompt],
            "args": ["-m", M, "-f", "{prompt}", "-c", "4096", "-b", "2048", "-ub", str(ub), "-t", "6", "--temp", "0", "--seed", "1", "-no-cnv",
                     "--no-display-prompt", "--moe-flash-mib", "4096", "--moe-flash-policy", "lfu", "--moe-flash-direct", "--moe-flash-io-threads", "4",
                     "--override-kv", "gemma4.expert_used_count=int:6", "-ngl", "0", "-n", str(n), *extra],
            "env": e, "wrap": ["sh", "-c", WRAP, f"/data/local/tmp/gemma/bench/out/mem-{rid}.tsv"]}

def hyb(rid, prompt, n, ub, extra=(), env=None):
    return run(rid, prompt, n, "llama-moe-hybrid", ["--hybrid-stage", X, "--hybrid-ub", str(ub), *extra], env)

runs = []
for q in ("q", "q2"):
    p = f"long-research-{q}"
    runs.append(run(f"c-{q}", p, 64))                                                    # pure CPU, llama-completion
    runs.append(run(f"o-{q}", p, 64, "llama-moe-hybrid", ["--hybrid-prefill", "off"]))  # pure CPU, the hybrid's batches (last token alone)
    runs.append(hyb(f"h512-{q}", p, 64, 512))
    runs.append(hyb(f"h1024-{q}", p, 64, 1024))
runs.append(run("sp-cpu", "long-research", 64))
runs.append(hyb("sp-h512", "long-research", 64, 512))
runs.append(hyb("sp-h1024", "long-research", 64, 1024))
runs.append(hyb("sp-h1024-verify", "long-research", 8, 1024, ["--hybrid-verify"]))
# CPU model loaded on a thread during the GPU phase (no CPU warm-up decode)
runs.append(hyb("sp-h512-pre", "long-research", 64, 512, ["--hybrid-preload"]))
runs.append(hyb("sp-h1024-pre", "long-research", 64, 1024, ["--hybrid-preload"]))
runs.append(hyb("h1024-q2-pre", "long-research-q2", 64, 1024, ["--hybrid-preload"]))
# decode length of the old 14.1 tok/s figure (short prompt, 128 tokens): hybrid against CPU
runs.append(run("sp-cpu-short", "prose-turn", 128))
runs.append(hyb("sp-h512-short", "prose-turn", 128, 512))
# per-token decode times (MOE_HYBRID_TOKEN_MS): pure CPU through the tool against the hybrid
TM = {"MOE_HYBRID_TOKEN_MS": "1"}
runs.append(run("tm-off", "long-research", 64, "llama-moe-hybrid", ["--hybrid-prefill", "off"], TM))
runs.append(hyb("tm-h1024", "long-research", 64, 1024, [], TM))
runs.append(hyb("tm-h1024-pre", "long-research", 64, 1024, ["--hybrid-preload"], TM))
runs.append(hyb("tm-h512-pre", "long-research", 64, 512, ["--hybrid-preload"], TM))
cfg = {"name": "gpu-moe-hybrid", "model": M, "repeats": 1, "warmup": 0, "sample_interval_s": 0.5, "current": True, "timeout_s": 420,
       "low_samples": 2, "min_avail_kb": 2000000,
       "cooldown": {"zone": "shell_max", "target_c": 38, "cpu_target_c": 50, "timeout_s": 300, "poll_s": 10, "min_wait_s": 5},
       "_about": "Hybrid: prompt on the GPU (stage-only context, one staging set), decode on the CPU engine, one process (tools/moe-hybrid). Binary opencl-hyb. Written by bench/hyb-gen.py.",
       "runs": runs}
json.dump(cfg, open(os.path.join(ROOT, "bench/configs/gpu-moe-hybrid.json"), "w"), indent=1)
print(len(runs), "runs")
